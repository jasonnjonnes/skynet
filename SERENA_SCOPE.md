# Which statement does "not" change?

## Test design

In the [previous experiment](SERENA_CONTEXT.md), a learned correction treated an unrelated label containing "not" as a reason to switch reports. This test gives every report one instance of "not". For example, the two observations below contain exactly the same words.

- The red lamp is not on. The blue lamp is off.
- The red lamp is on. The blue lamp is not off.

The target is specified separately by a prompt such as "Check red." Switching to "Check blue." requires the same report in this example. If both printed states had been "on", the switch would require the other report. Both behaviors are tested equally often. The synthetic environment treats each lamp as binary.

The experiment reuses the 16 streams of conflicting reports, activity features, and six decoded answers per report from the previous run. Each activity still has its own rule about which situation indicates a reliable report. The environment attaches the old red-on report to the description where the queried lamp is on. That pairing preserves the previous answer keys. It is hidden from the learner. During practice the learner gets only the score for the report it chooses. With two opposed options and deterministic feedback this is a strong teaching signal.

Each stream gets 32 practice trials on red and blue lamps. Each of four activities occurs once for each combination of two literal states per lamp and two queries. The 512 previously held-out tasks are each evaluated in all eight combinations for each wording. They are fresh to the controller during this run, but were used in the earlier experiment. Three reader fits reuse those tasks. The number of independently written new sentence patterns is **six**. Reusing tasks across phrasings, readers and questions does not create additional independent examples.

## What changes inside the system

- The regional model processes the query and each description as one speech event from a clean state. We capture both its subconscious state and the address it proposes for memory. The core runs again from disk for the exam. The three earlier readers' downstream answers are cached so every controller is scored against the same possible consequences.
- The experimental controller crosses the difference between the two representations with activity features. Online recursive least squares updates a small matrix after each choice, with ridge 0.01. It uses earlier practice features for the gain calculation. Only the resulting weights persist to the exam. There is no backpropagation. An additional control uses the previous delta update on the same focused features.
- The focused reader has a built-in advantage. We give it the query word and retain sentences containing an exact match. It sums projected token vectors per sentence and squares componentwise. It receives no negation rules. We compare it with unordered word pairs using the same filter, the same calculation with one random vector table, query-relative word windows, full text, word counts and shuffled feedback.
- The exam process reads frozen weights and inputs, saves scores, and checks that its weights stayed fixed. Only the subsequent grading stage opens test keys and cached test answers. A tie always selects the first entry. The stricter order test requires success with the entries in both orders.

## First run

Accuracy is the percentage of the six downstream answers scored correct, averaged over tasks and reader fits. For these tasks, the reader produces six correct answers for the reliable report and zero for the other. This makes report selection and answer accuracy numerically identical.

| Features used by the controller | Familiar wording | Reverse color order | Amber and violet | Unrelated label | Six new phrasings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native subconscious state | 100% | 62.50% | 75% | 54.88% | 54.17% |
| Native memory address | 100% | 50% | 87.50% | 100% | 68.75% |
| Focused sentence with projected token vectors | 100% | 100% | 100% | 100% | 75% |
| Focused sentence with random vectors | 100% | 100% | 100% | 100% | 75% |
| Unordered pairs within the focused sentence | 100% | 100% | 100% | 100% | 75% |
| Word pairs in windows around the query | 100% | 100% | 100% | 100% | 87.48% |
| Word counts | 50% | 50% | 50% | 50% | 50% |
| Projected sentence features without query filtering | 75% | 75% | 75% | 87.50% | 62.50% |
| Focused features with the previous delta update | 54.30% | 54.30% | 54.30% | 54.30% | 51.43% |
| Focused features with shuffled feedback | 52.73% | 52.73% | 54.30% | 54.30% | 51.89% |

The label panel moved "not" from a lamp statement into a quoted label. The sentence filter removes the label by design. Its 100% says very little about language understanding. On the three new forms joining both lamp descriptions into one sentence, unordered whole-sentence features cannot distinguish the alternatives.

The best initial result came from counting word pairs within four and eight words of the exact query match, separately on each side and together. That reader answered both question directions correctly 79.12% of the time when the answer needed to flip and 87.33% when it should stay the same. It succeeded on all eight variants of a task only 66.68% of the time. Its score dropped to 50% on the long relative-clause example. Serena's native subconscious features got zero of the required question flips right in both directions across the six phrasings.

## Second run with eight fresh phrasings

After seeing the first six results, we added a reader that combines the two kinds of evidence. It normalizes the sentence and window differences separately and concatenates them. We compared counting word pairs, using Serena's projected token vectors, and substituting random vectors in both calculations. The radius and update rule were unchanged. The original ten policies reproduced their weights exactly from the same practice inputs. The new evaluations used orange and silver lamps and eight additional independently written sentence patterns, four single sentences and four pairs of sentences. The label control was kept fixed.

| Reader | Answer accuracy | Got both right when query should flip choice | Got both right when query should preserve choice |
| --- | ---: | ---: | ---: |
| Native subconscious state | 67.68% | 0% | 83.20% |
| Native memory address | 65.63% | 6.25% | 93.75% |
| Sentence word pairs | 75% | 50% | 75% |
| Local word pairs | 90.63% | 75% | 93.75% |
| Combined word pairs | **96.88%** | 87.50% | 100% |
| Combined projected token vectors | 87.50% | 81.25% | 75% |
| Combined random vectors | **96.88%** | 87.50% | 100% |
| Combined word pairs with shuffled feedback | 52.45% | 44.36% | 15.76% |

The combined word-pair reader passed seven phrasings perfectly. It scored 75% on the remaining one, where a long description separated a lamp from its state in a shared sentence. For example, "While the silver lamp near the entrance is on, the orange lamp at the far end of the hallway is not on." The average hides that failure. The projected reader also struggled with the longer descriptions.

**Interpretation.** Feedback improved a small experimental controller that already had a way to match a query to nearby words. It transferred the learned choice across a restart, new colors and some changes of phrasing. One random vector table equaled the best score. The controller reading the native subconscious state never answered both queries correctly when the required choice changed in either set of new phrasings. The experiment offers no evidence that the core acquired this ability, that its learning algorithm improved itself, or that this extends to unconstrained dialogue.

A useful next test is to learn which words belong together directly from the native sequence of token states. Keep the same switch tests and add examples where the query is a pronoun or a description so exact word matching cannot locate the target.

The full software suite passed 161 tests. These check the implementation independently of the above model scores.

## Reproduce

Run in Bash under WSL at the repository root, with the GPU environment active, the regional checkpoint in `.serna/serena-regional`, and the prior [context experiment](SERENA_CONTEXT.md) outputs available. A new directory is used because each result file is write-once.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/scope-repeat-XXXXXX")
args=(--source "$D/serena-context" --cache "$D/serena-short-trials/clean.safetensors"
      --adaptive "$D/serena-two-facts/adaptive")
for stage in prepare capture practice exam test score
do
    python -m serna.scope_trial "$stage" --store "$P" "${args[@]}"
done
for stage in practice exam test score
do
    python -m serna.scope_trial "$stage" --store "$P/replication" --repeat-from "$P" "${args[@]}"
done
```

The original outputs are under `D:/Skynet-Training/serena-scope/` and its `replication/` subdirectory. Each contains `policy.safetensors`, `exam-text.json`, `exam-native.safetensors`, `logits.safetensors` and `report.json`. The raw score files include differences from baselines with bootstrap intervals across streams. Those intervals hold the wordings fixed. They cannot estimate uncertainty over new language. No chat defaults or core weights were changed.
