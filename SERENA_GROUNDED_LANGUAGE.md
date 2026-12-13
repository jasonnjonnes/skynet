# Can Serena learn words from demonstrations?

**She learned new mappings without awake backpropagation and used them in combinations she had never seen.** The strongest evidence is a test with no isolated definitions and no six-object shortlist. Serena's writer got 460 of 512 commands right. Adam got 483. A simple symbolic learner with a fixed-order assumption solved the entire task, so this experiment cannot establish general language understanding.

The main problem for continual learning was interference. A new process could read the first language from the saved weights. Learning a second vocabulary in the same system made the first much harder to access. No method learned the second language faster overall than a fresh learner on that same language.

## 400 demonstrations, zero definitions

These are additional tests on the **same four seeds** as the main trial. Each teacher showed 400 three-word utterances paired with their events. Every test pair of participants was withheld from both languages' lessons. Four randomized vocabularies gave 512 commands, including 256 pairs where the two participants traded places. Scores require an exact match.

| Method | Isolated meanings | Six visible objects | All 80 objects | Both directions, all 80 | Produce three words |
|---|---:|---:|---:|---:|---:|
| Serena awake | 97.25% | 98.05% | 89.84% | 80.08% | 66.60% |
| Serena with sleep | 96.75% | 97.85% | 89.45% | 79.69% | 65.82% |
| Online Adam | 98.25% | 99.02% | 94.34% | 88.67% | 85.55% |
| Sum of associations | 96.75% | 81.25% | 46.48% | 21.09% | 43.75% |

Opening the scene increased the number of possible events from 600 to 126,400. The four methods reproduced every original six-object choice on a second pass before being scored with all 80 objects. This is a change in evaluation, with no additional study credit. Word production chooses among all 200 forms at each of three positions. The number of positions is given.

Serena's six-object comprehension climbed from 53.32% after 100 demonstrations to 83.20%, 92.58% and 98.05% after 200, 300 and 400. Isolated meanings reached 48%, 77%, 91.25% and 97.25%. Adam learned isolated meanings substantially sooner, reaching 76% and 97% at 100 and 200.

**Shortcut check.** A [symbolic control](serna/grounded_order.py) kept six possible orders and a word table for each. It discarded an order when the same word implied conflicting meanings. It used the already segmented symbols and structured events directly. In five or six demonstrations it knew the order. It answered 89.45% of commands after 100 demonstrations and 100% after 200 on every seed. This is a strong assumption about how the languages work. It shows that this task can be solved by a table with a simple rule. Exact whole-sentence lookup had no hits.

## Main trial with explicit naming lessons

The main comparison used four rounds, each with 100 isolated naming demonstrations followed by 100 three-word events. Every method saw identical examples in the same order. After 800 lessons, all four recognized every isolated meaning. A dictionary given the 100 isolated definitions inferred the order after one more example and solved every command. A table keyed by full sentences abstained on all new commands.

| Method | 200 lessons | 400 | 800 | All 80 objects at 800 | Produce three words | After restart |
|---|---:|---:|---:|---:|---:|---:|
| Serena awake | 50.98% | 80.27% | 96.68% | 85.16% | 74.22% | 97.66% |
| Serena with sleep | 50.00% | 81.05% | 97.66% | 85.55% | 73.83% | 97.46% |
| Online Adam | 52.34% | 86.52% | 99.61% | 96.29% | 86.33% | 99.61% |
| Sum of associations | 46.29% | 66.21% | 84.38% | 50.78% | 47.66% | 84.38% |

Columns with lesson counts and restart measure exact command comprehension in the six-object scene. Sleep added five correct answers out of 512 in the main trial. It lost one in the demonstrations-only trial. All 96 scheduled sleep updates across the main streams had nonzero gradients and changed the replayed matrix. Four seeds are too few to call those small accuracy differences reliable.

For example, the first two exam commands on seed 76213 were `kuna zafo rehu` and `rehu zafo kuna`. The awake model assigned action 2 to object 32 acting on 68, then to 68 acting on 32. Asked to produce the same utterances from the events, it produced the first exactly and then said `doro zafo kuna`. This illustrates the gap between comprehension and production.

For restart, a separate CPU interpreter evaluated the saved long-term matrix with the fixed codebook. Serena has a slow matrix distinct from her live fast one. Adam and association save their only matrix. No learned examples, previous utterances, optimizer state or writer history fed the decoder. Replaying the live matrix separately matched all original first-language endpoint predictions exactly. The small gain for Serena after restart reflects selecting the slow matrix.

## Does previous experience help?

Each live learner continued through another 800 lessons in a second language with the same order and different words for the same things. An independent learner started from the original state on that exact second course. The last column averages the difference over the learning curve, weighting intervals by the number of observations.

| Method | Old words after L2 | Old commands after L2 | L2 final, continued | L2 final, fresh | L2 curve advantage |
|---|---:|---:|---:|---:|---:|
| Serena awake | 17.50% | 59.96% | 97.07% | 98.24% | −6.57 pp |
| Serena with sleep | 18.25% | 58.59% | 95.90% | 97.85% | −7.24 pp |
| Online Adam | 75.50% | 92.77% | 99.22% | 99.22% | −5.33 pp |
| Sum of associations | 97.75% | 79.49% | 82.23% | 87.50% | −14.01 pp |

All 16 method-by-seed comparisons had negative area differences. This measures the combined effect of prior learning and interference. It does not isolate whether the writer itself improved. Old-word comprehension is a useful diagnostic because the input uniquely identifies the language. For bilingual production, the very same event could be described in either language and there was no language cue, so production after L2 is ambiguous.

## Can uncertainty guide the next lesson?

A separate awake learner first saw 100 definitions and 20 common demonstrations. On each of 80 more turns it saw four candidate utterances from the study pool. A fixed rule asked for the demonstration with the lowest mean bit confidence from the verifier. The random control had the same offers and could reveal one outcome per turn. Only chosen outcomes were available for writes.

Uncertainty yielded 268/512 correct commands versus 253/512 for random, winning on three seeds. It got 69/256 reversal pairs versus 70/256. This is weak evidence for uncertainty sampling. The experiment used a prescribed question policy and did not measure spontaneous curiosity.

## What changed during learning

- The [regional model](SERENA_BASE.md) supplied frozen SPEECH states for 200 distinct invented words. Their projected features used no meanings. The simulation provides presegmented words, one or three slots, 80 objects, 20 actions and separate event channels for who acted, what happened and who received it. Two seeds put the actor first and two put the actor last. Positions and a shared identity component are built into the representation. The alignment and word meanings are hidden.
- All methods start with an empty 128 × 768 association matrix. Serena's previously trained 8,612,675-parameter hybrid writer changes fast and slow weights using local activity and feedback from the verifier's frozen bit-confidence head. This test adapts its input statistics to the new event code. It uses neither the full recurrent verifier nor a live language-generation loop. The 2.7B regional core stays fixed. The default checkpoint is unchanged.
- The awake condition disables gradients during learning. The sleep condition trains a private writer copy every 100 observations. It differentiates through eight recent writes using the next 16 observed events, then reconstructs that 24-example suffix once from its original starting state. The writer was previously trained with gradients in both conditions.
- Adam takes one backpropagation step per example on the same-sized mapping using masked binary cross-entropy. A separate development language selected 0.003 from 0.0003, 0.003 and 0.03. The association control simply adds each observed event vector times the word vector transpose. The three rules differ in how inactive rows evolve. The comparison matches teacher observations and allows differing computation.
- Exam inputs feed a read-only decoder. The world provides words and visible objects for comprehension, and the event alone for production. Scores compare saved predictions with regenerated labels. Novelty concerns participant combinations, with known words and one fixed grammar. This is a synthetic grounding experiment with structured feedback.

The next useful test would hold out entire constructions, allow multiple word orders with explicit cues, and compare against the consistency table. Measure retention of old words during L2, including whether interleaving examples from both languages during sleep improves the tradeoff at an equal replay budget.

## Reproduce

The original artifacts are in `D:\Skynet-Training\serena-grounded-20261213\trial`. The parent identity begins `9e8da6451d5c`, the practiced writer lineage `7ed3c35119fd`. With the same active base and archive, use a new directory from WSL.

```sh
source .venv-gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
archive=/mnt/d/Skynet-Training/serena-learner-benchmark-20261213/0-2048-loop
out=/mnt/d/Skynet-Training/serena-grounded-repeat
python -m serna.grounded_codes "$out" "$archive"
python -m serna.grounded_study "$out" trial
python -m serna.grounded_study "$out" trial --grade
python -m serna.grounded_dictionary "$out/trial"
python -m serna.grounded_inquiry "$out" trial
python -m serna.grounded_demonstrations "$out" trial
python -m serna.grounded_order "$out/trial"
python -m serna.grounded_audit "$out" trial
python -m serna.grounded_audit "$out" trial --demonstrations
python -m unittest discover -s tests -p 'test_grounded_*.py'
```
