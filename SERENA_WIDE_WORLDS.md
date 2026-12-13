# Does changing the core help Serena learn the next world?

**The writer improved on new tasks. Allowing it to change the shared core added no benefit in this run.** The expanded arm gained 5.69 percentage points over ten cycles (paired 95% interval +5.57 to +5.80). Keeping the core fixed gained 5.75 points (+5.64 to +5.86). The difference was small and negative at −0.065 points (−0.082 to −0.049). All three seeds favored the fixed core. Neither arm beat the strongest table overall.

The original writer given exact sensor features did beat that table by 1.00 point across the full mix. It also outscored the expanded regional model by 9.03 points. This isolates a large cost associated with the current regional representation. The writer had previously trained on the direct features, so differences in familiarity and signal distortion both matter.

## Does the same amount of experience go further?

| Predictor | Overall | Clean at 16 | Both states correct at 16, clean | Rule change at 16 | Clean at 32 |
|---|---:|---:|---:|---:|---:|
| Exact lookup | 28.87% | 28.87% | 0.00% | 28.87% | 28.87% |
| Nearest neighbor | 35.83% | 46.36% | 16.80% | 30.25% | 53.01% |
| Majority effect | 28.38% | 29.69% | 0.00% | 28.61% | 29.76% |
| Ridge regression | 20.74% | 32.45% | 12.13% | 15.97% | 48.54% |
| Signed rule votes | 52.79% | 82.46% | 74.37% | 26.65% | 84.63% |
| Two-input table, last eight | 37.95% | 59.80% | 41.70% | 45.56% | 58.83% |
| Two-input table, all examples | 52.94% | **94.84%** | **91.97%** | 26.73% | **99.90%** |
| Initial regional model | 39.23% | 58.33% | 35.34% | 33.52% | 69.33% |
| Trained writer, fixed core | 44.98% | 66.87% | 45.86% | 33.32% | 75.90% |
| Trained writer, expanded core edits | 44.91% | 66.73% | 45.56% | 33.31% | 75.85% |
| Direct inputs, initial writer | 50.24% | 80.94% | 70.62% | 40.30% | 81.33% |
| Direct inputs, trained writer | **53.94%** | 81.56% | 70.39% | 38.29% | 82.77% |

On the expanded arm, the fraction of world, condition and seed combinations that reached at least 75% accuracy at any sampled budget rose from 35.19% to 63.31%. The fixed core reached 63.54% and the full rule table reached 87.15%. The first five cycles added 5.00 points to the expanded arm. The next five added 0.69. This is evidence for a trained learner using experience more effectively with diminishing returns. It does not demonstrate a self-directed or accelerating cycle.

| Cycle | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed core, % | 39.23 | 41.64 | 42.96 | 43.70 | 44.00 | 44.28 | 44.52 | 44.75 | 44.87 | 44.92 | 44.98 |
| Expanded, % | 39.23 | 41.59 | 42.90 | 43.62 | 43.93 | 44.23 | 44.46 | 44.69 | 44.82 | 44.86 | 44.91 |

## What transferred?

The 26,401 clean pairs with genuinely different effects expose the main weakness. At 16 observations, the expanded arm's paired score improved from 54.62% to 70.55% on switches and 43.26% to 57.22% on parity. On the unfamiliar conjunctions it rose only from 8.13% to 8.92%. Nearest neighbor reached 18.83% and the full rule table reached 79.33% there. Even on single states in this family the expanded arm scored 44.15%, below the 49.00% from copying the input. The gains were concentrated in types of rules the writer had practiced.

At 16 observations with random bit errors the expanded arm scored 52.34% and the full table scored 39.22%. With the brief noise burst they scored 46.50% and 44.14%. With a rule replacement the expanded arm beat the table using the full history but fell well short of the one that simply dropped older examples. The historical controls reproduced all original full-table predictions at all six budgets and in all four conditions before scoring.

### Where the direct writer beat the full table

This supplementary comparison uses the same practice, observations, buttons, queries and grading. Each entry averages over the six observation budgets. The intervals were computed after examining the primary results. There is no adjustment for multiple comparisons.

| Condition | Direct writer after training | Full table | Difference in points, 95% interval |
|---|---:|---:|---:|
| Clean | 67.18% | 78.75% | −11.57 [−11.89, −11.25] |
| Independent bit errors | 52.68% | 43.40% | +9.27 [+8.80, +9.76] |
| Rule change | 38.80% | 33.18% | +5.63 [+5.29, +5.95] |
| Error burst | 57.09% | 56.43% | +0.66 [+0.24, +1.08] |
| Overall | 53.94% | 52.94% | +1.00 [+0.72, +1.27] |

The three advantages over the full table were +1.04, +1.78 and +0.17 points. The direct writer's own 3.69-point improvement came mainly from handling independent errors (+7.62) and error bursts (+6.69). Its performance on changing rules decreased by 0.38 points. Paired accuracy on clean, unfamiliar conjunctions at 16 observations fell from 12.57% to 11.86%. The aggregate win depends on the chosen mixture of conditions. It gives little evidence for better transfer to new rule types.

## What stayed stable?

The [stored-skill test](serna/wide_world_audit.py) reuses the original slow matrices without further learning. After ten cycles, 99.15% of 1,702,863 previously correct predictions remained correct. The minimum across cycles was 99.14%. There were 14,536 losses and 13,791 gains across the three seeds and four conditions. Keeping the final fast matrices fixed and restoring just the original query representation improved 32-observation accuracy by 0.047 points.

Relearning the same tasks from empty memory asks a different question. At 32 observations, the expanded arm lost 5.24% of the predictions it had originally made correctly and recovered 334,942 others. The fixed arm lost 5.01%. The language check kept 349–350 of 350 original correct next-token predictions over 957 targets throughout the run. This is a small check on a weak language baseline. No experiment-wide tolerance was specified. The losses would have failed the historical zero-loss condition for permanent edits. The [recovery analysis](SERENA_RECOVERY.md) measures temporary declines. The [current policy](SERENA_JOINT.md) uses net benefit.

## Does Serena look for useful information?

Two separate panels of 72 additional worlds test different behaviors.

* [Unprompted choices](serna/wide_curiosity.py) leave all six actions available. The core sees three identical outcomes followed by another repeat or a change. Swapping the two outcomes counterbalances their identities. After training, the mean rate of choosing ASK or INVESTIGATE was 20.14% on repeats and 17.82% after changes. The paired intervals for the immediate change in combined probability included zero for all seeds. These are preferences from the native action head. The actions were not executed. Novelty alone did not reliably elicit inquiry.
* [Choosing experiments](serna/wide_explore.py) gives each policy four observations, then requires it to pick one candidate from each of four groups of four before any more outcomes arrive. Only those four outcomes are shown. The expanded learner scored 38.98% after random choices, 39.10% when ranking candidates by its learned critic, and 39.80% using a programmed least-confidence policy. The critic's advantage over random was +0.12 points (−0.40 to +0.64). The programmed policy gained +0.81 points (+0.34 to +1.30). The policy supplies the incentive to explore. These results fall short of evidence for spontaneous curiosity.

## What the learner sees

The [main exam](serna/wide_world_exam.py) uses 72 new circuit worlds, 24 each for single switches, parity and conjunctions. Each has 4,096 states and 24 buttons. Practice includes switches and parity. The conjunction family tests transfer to a different kind of rule. Each button gets its own empty memory. Only the shared learner and its sensor representation carry over across cycles.

All predictors see the same sequence of examples for each button. A learner observes a state and what happened after pressing the button. It gets no diagram, family label, switch time, teacher hint or feedback on its exam predictions. There are 128 unseen queries per button, giving 221,184 predictions per condition and observation budget per run. All twelve output bits have to match. Each new evaluation starts over on the same withheld panel. Predictions for every cycle are saved before the [main grader](serna/wide_world_score.py) runs.

* The primary score averages exact accuracy after 4, 8, 12, 16, 24 and 32 observations, giving equal weight to the four conditions and three seeds. The paired 95% intervals resample whole worlds within families 10,000 times, conditional on these three writer seeds. Consecutive cycles reuse the same worlds.
* The conditions are clean observations, independent 5% bit errors, an unannounced rule replacement after 4–12 observations per button, and a burst of 25% bit errors during observations 9–12. Grading always uses the clean current rule.
* In [paired challenges](serna/wide_tables.py), changing one input bit must change the effect of the button. Credit requires both predictions to be exact. This tests sensitivity to relevant differences in the state.
* Exact lookup always misses because the test states are disjoint. It leaves the state unchanged. Nearest neighbor transfers the changes observed at the closest states. A stronger table searches all two-input subsets for each output and learns a four-entry rule by voting. That is a useful structural assumption in these worlds. The [additional controls](serna/wide_recency.py) include a table limited to the last eight observations, signed rule votes, majority and ridge regression.

## What changes across cycles

The [training run](serna/wide_world_train.py) pairs two copies of the same step-1,000 writer for each of seeds 7, 19 and 41. Both start with the same 2.75B regional checkpoint. A [sensor encoder](serna/wide_world_core.py) maps signed bits, pair products and a constant through all 16 layers. A frozen linear readout is fitted once on all 4,096 possible unlabeled inputs, including configurations used later in testing. Its target is the public sensor features. It never receives any button outcomes. The readout reconstructs 96.78% of feature signs, with root mean square error 0.476. We cache those representations. The numerical writer uses them for both observation and prediction. The raw state is still used to express an observed change and apply a predicted one.

Both arms use the same [confidence monitor](serna/circuit_experience.py) and 6,715-parameter writer. The writer updates fast and slow memories from live examples without backpropagation. Each sleep cycle uses four AdamW updates on separate practice batches containing 16 tasks each. Every task has 16 examples and 40 practice probes. [Delayed credit](serna/circuit_sleep.py) measures how omitting each block of four writes affects the final practice predictions. This is supervised training of an update strategy. The schedule and objective are programmed.

One limitation is that the monitor was designed for bipolar features. Continuous readouts can occasionally give a weight above 1 when blending a proposed update. A separate CPU spot check on the first six worlds with seed 7 found this in fewer than 0.01% of coefficients in both arms, with a maximum near 1.04. The CPU burst draws can differ from the GPU draws. This diagnostic did not change the measured runs, and the effect on accuracy is unknown.

Only the expanded arm also edits the regional core. The 16 largest practice error signals on the sensor representation are mapped through the writer into bounded [neuron group changes](serna/wide_plasticity.py) in language, memory, reasoning and prediction. This uses a projection from the final block to select earlier paths, a heuristic. There is no dense core backpropagation. A maximum of eight paths per region per layer can change per cycle. The edits persist into later cycles. The expanded arm uses more compute at identical practice exposure. The [direct-input reference](serna/wide_reference.py) repeats the training using the exact features on which the writer was originally trained.

The [edit ledger](serna/wide_ledger.py) counted 1,835,511, 2,016,763 and 2,084,239 distinct weights differing from the starting point after cycle ten, out of 1,711,276,032 eligible per run. All 16 layers were involved. The core's subconscious and monitor regions stayed protected. The separately trained writer changed in both arms. Each restored model reproduced its original edited rows byte for byte and all original sensor encodings. The source checkpoint and chat defaults are unchanged.

## Reproduce

Run from the repository using the local WSL GPU environment, previous writer checkpoints, verified regional checkpoint and validation text. Use a fresh output directory. The reported run used `D:\Skynet-Training\serena-wide-cycles`.

```bash
set -e
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
R="$D/serena-wide-retest-$(date +%s)"
python -m serna.wide_world_train --source "$D/serena-subconscious" \
  --checkpoint "$D/serena-verifier/regional-verified" --store "$R"
for stage in wide_world_exam wide_world_score wide_tables wide_world_audit \
             wide_recency wide_explore wide_reference
do
  python -m "serna.$stage" --store "$R"
done
```
