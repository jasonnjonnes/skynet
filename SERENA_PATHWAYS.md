# Does connecting groups improve transfer?

The [metaplastic hybrid](SERENA_METAPLASTICITY.md) is the active base again. The prior [relational transfer study](SERENA_RELATIONAL_TRANSFER.md) is archived. Neither arm of this experiment contains its matching equations, fitted roles, learned admission network, disagreement bonus or cross-task sleep objective.

**The connections changed internal activity and the writer's updates, with no convincing advantage in accuracy.** No weights were trained specifically for this comparison. There was no sleep or persistent commit. Both arms adapted locally from visible observations using the same hybrid writer and neural verifier.

The [follow-up experiment](SERENA_GROUP_WRITER.md) gives the writer direct group signals and trains persistent connection strengths on separate practice lessons.

## What changed

* The control is the verified 2,751,406,654-parameter Serena with the 9,009-parameter hybrid writer and normal communication between six regions.
* The experiment enables up to 1,920 additional directed connections between the eight neuron groups in each region and groups in the other five. [The existing pathway code](serna/custom.py) uses the first communication round to influence the second. Local signed feedback changes the temporary connection strengths. There are no additional learned parameters.
* Each arm uses the same loaded weights, tokenizer, calibration and 908 memory and skill entries. The only control switch is `core.group_paths`, set before creating the episode. We compared the two manifests. Among their model and auxiliary files, only `config.json` differed. The separately stored sleep tensors and library weights matched exactly. On disk, library key re-normalization changed some float64 coordinates by at most 2.23 × 10⁻¹⁶. Both arms share the same loaded values. [World retrieval](serna/skill_index.py) indexes behavior from stored weights.
* A normal reset clears the additional connections. For a second test the evaluator explicitly copies just the connection matrix into an otherwise fresh session. No eligibility traces, writer matrices, answers, prompts, hidden states or assignments cross the reset. This tests whether an existing pattern helps when supplied. It does not establish autonomous selection, retention across restarts or faster learning after sleep.

## Matched simulation

The [GPU exam](serna/pathway_exam.py) uses the same four seeds and 40 tasks as the archived paired comparison. In each task, the learner received 24 source observations in blocks of eight. It saw fresh target readings and predicted 24 withheld outcomes after 1, 2, 4, 8 and 16 observations. All 12 bits must be correct. The early score averages the first four budgets. The 3,840 early scores include repeated questions at different budgets. There are 40 independent target tasks.

| Condition | Early exact | After 8 | After 16 |
|---|---:|---:|---:|
| Base | 19.0365% | 42.92% | 78.02% |
| Connected, fresh | 19.036% | 42.92% | 78.02% |
| Connected, copied from related source with reassigned inputs | 19.0625% | 43.02% | 78.02% |
| Same source with group identities scrambled within regions | 19.036% | 42.92% | 78.02% |
| Connected, copied from unrelated source | 19.036% | 42.92% | 78.02% |

Across 3,840 early predictions, the base got 731 right and the related-source intervention got 732. One task improved, 39 tied, and none declined in early exact accuracy. At 16 observations the totals were identical. With normally reset links there were no output sign changes at any budget. Carrying related links changed two of 57,600 individual output decisions across all five budgets. Regional summaries, the writer's fast weights and logits all changed. The largest absolute logit difference was 0.0088. The matched result is too small to establish transfer.

A first GPU check caught a numerical difference on repeat. The reported run used deterministic operations where supported. PyTorch warned about CUDA cumulative sums. The duplicated base and related-source passes agreed exactly on all measured tensors across the 40 tasks in both paired panels.

### Earlier mechanisms held out

The original control has an older [within-task fitting routine](serna/skill_circuits.py) from eight readings onward. In a separate diagnostic both arms used an empty memory and skill library with composition explicitly disabled. The original sensor features, including pair products, and native predictor remained. Early scores were 18.099% for base and 18.125% with carried links. Both reached 60.42% after 16. The same one-answer difference occurred on the same panel. This is a robustness check on the original inputs.

### Twenty-four prior tasks

We reused the earlier 24 source tasks and second set of 40 targets. Removing the matcher removed its store of 24 fitted profiles. Instead we passed one matrix through the 24 experiences in a fixed order, resetting everything else between lessons. Every fresh target received a copy of that same last matrix, without source selection. Both arms saw the same source and target lessons. Base, fresh connections and carried connections each scored 19.14% early, 43.85% after eight observations and 76.35% after 16. This uses the original data and a different memory mechanism. It measures no automatic selection from a bank.

## Separate cross-subject language check

The [exploratory text probe](serna/pathway_text.py) kept all binary-world code out of language prediction. Studio processed four short lessons about wages, equal sharing, two required keys, or two independent buttons. Both arms read the same lessons. Afterward each test began from a fresh state. The carried condition supplied just the group connections from one lesson. The evaluator also tried the contrasting lesson with the same scoring words. The test evaluated the ordinary next-token forecast on a fresh prefix, without a chat transcript or a request to select from choices.

For example, after reading about dividing one jug among people, Serena saw separate prefixes about travel time as speed rises or falls. A second set related the switches on a lamp to the behavior of a logic gate and other equipment. Each of the 12 cross-subject pairs required opposite completions. Only the grader compared the two possible words after collecting full-vocabulary scores.

| Probe | Base | Fresh links | Related links | Contrasting links |
|---|---:|---:|---:|---:|
| Preferred word on source paraphrases | 4/8 | 4/8 | 4/8 | 4/8 |
| Preferred word across subjects | 12/24 | 12/24 | 12/24 | 12/24 |
| Both directions right across subjects | 0/12 | 0/12 | 0/12 | 0/12 |
| Correct unrestricted first token across subjects | 0/24 | 0/24 | 0/24 | 0/24 |

Each of the four Studio lessons produced 1,920 nonzero links. With related links, the model still preferred “up” over “down” and “on” over “off” on every prompt. A single preference reaches 50% because the answers are balanced. This small hand-written probe cannot establish that Serena acquired the source relationship in the first place. It gives no positive evidence of cross-subject transfer. A failure to express a relationship through a particular word cannot locate the cause of the failure.

## Reproduce the checks

The verified control is `serena-meta-base-20261212` (`9e8da6451d5c`). The experimental generation is `serena-pathways-20261213` (`63b64cd462da`). Both are under `D:\Skynet-Training`. The GPU reports are `serena-pathways-check-20261213.json` and `serena-pathways-check-20261213.text.json` in the same directory. The experiment does not change the default or persist any exam inputs into the model.

In WSL from the project directory, use new output paths.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m serna.pathway_exam \
  --base "$store/serena-pathways-20261213" \
  --output "$store/pathways-recheck.json" \
  --text-output "$store/pathways-recheck.text.json"
```

To create an independent copy of the experiment, load the clean metaplastic parent and save to an unused directory.

```python
from serna.base import load_base

base = load_base("/mnt/d/Skynet-Training/serena-meta-base-20261212")
base.enable_pathways()
base.save("/mnt/d/Skynet-Training/serena-pathways-rebuild")
```
