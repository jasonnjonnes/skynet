# Can Serena reuse a lesson when the controls move?

**The carried weights changed decisions in a new session. The new group connections showed no advantage on the main comparison.** Moving two inlets while leaving the mode switch and output in place gave the connected writer 61.72% with the right lesson, 50.00% with no lesson and 38.28% with the opposite lesson. The matched base scored the same. A three-input table reached 72.75%.

## World and controls

The [simulator](serna/relay_world.py) presents 12 binary sensors. A source relay and target flow indicator share a rule. In one mode the output toggles only if both paths are open. In the other, one path suffices. Each physical layout comes in two versions with opposite meanings of the mode switch. The mode has no effect when the two inputs agree. This is an abstract sensor simulation. It tests reuse of relationships under changes in wiring. It does not require knowledge of electricity, plumbing or English.

Serena sees 24 pairs of before and after states. The source settings cover all eight combinations three times, in shuffled order with distractor readings. Both versions have the same toggle frequency. The [runner](serna/relay_exam.py) resets the episode and installs only the resulting 12 × 79 slow weights into the new session's starting local matrices. It carries no transcript, hidden state, learned temporary pathways, source observations or verifier history. The evaluator explicitly chooses which weights to carry. Automatic selection of a memory is a separate problem. The native neural verifier and local writer process the observations without gradients, sleep, persistent edits or training on the questions.

The first eight target examples have agreeing inlets. Both rule versions generate identical target observations. The main score uses **four** of those examples and then measures the one affected output on 16 new states with disagreeing inputs. The learner predicts all 12 outputs. Only the grader knows which output to score, what the wiring means and which outcomes should change. Reversing just the mode switch within each adjacent probe pair flips the correct answer. The 16 other probes check agreeing inputs. No full input vector appears twice within a layout's lessons and probes. The final eight target observations reveal the mode convention for the subsequent adaptation check.

There are 32 independently drawn layouts across four seeds, with two rule versions and 16 diagnostic queries per layout, giving 1,024 primary decisions per condition. The [grader](serna/relay_score.py) resamples whole layouts together for paired 95% bootstrap intervals. Results describe this small simulation. Changing all sensors removes any systematic cue to where the switch and output moved before informative target examples arrive. That last condition is a negative control.

## Results at four target observations

| Learner | Same wiring | Two new inlets | All roles moved | Agreeing inputs, new inlets | All 12 outputs exact, new inlets |
|---|---:|---:|---:|---:|---:|
| Original active Serena | 70.51% | 60.74% | 50.00% | 56.54% | 56.54% |
| Matched uncapped base | 71.48% | 61.72% | 50.00% | 60.84% | 58.54% |
| Matched uncapped connected | 71.48% | 61.72% | 49.90% | 60.84% | 58.54% |
| Base without the fitter or library | 59.38% | 58.01% | 50.00% | 61.52% | 56.88% |
| Connected without the fitter or library | 59.38% | 58.01% | 49.90% | 61.62% | 56.93% |
| Exact lookup | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% |
| Per-output majority | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% |
| Nearest neighbor | 69.14% | 64.65% | 50.00% | 58.40% | 61.52% |
| Linear ridge regression | 85.16% | 66.70% | 50.00% | 60.16% | 63.43% |
| Tables using up to two inputs | 50.68% | 59.67% | 50.00% | 55.27% | 57.47% |
| Tables using up to three inputs | 99.61% | 72.75% | 50.00% | 51.76% | 62.26% |

The first three columns measure the diagnostic output only on disagreeing inputs. The last column requires a perfect 12-bit prediction on each of all 32 probes. [Table baselines](serna/relay_tables.py) and the linear learner get the same examples and may retain their entire raw history. The table search fits each output independently and favors simpler models on ties. Serena has its usual single-sensor and pair-product inputs. Its integrated system includes an existing programmed fitting routine from eight observations onward and a skill library. The two isolation runs disable both across both lessons. No archived relationship matcher ran.

With new inlets, the connected writer gained 11.72 percentage points over empty memory (95% interval +8.89 to +14.75). It gained 8.01 points (+5.66 to +10.55) with both the fitter and library disabled. Its difference from the original active model was +0.98 points (−0.20 to +2.15). It trailed the three-input table by 11.04 points (−14.84 to −7.23). It also lost accuracy on agreeing inputs when the old lesson was carried, from 69.14% to 60.84%. On the primary probes, changing only the carried lesson changed the decision in 42.58% of matched cases. It answered both versions correctly in 33.01% of cases.

## When can the model use memory?

| Target observations | No lesson | Correct weights, new inlets | Swapped weights, new inlets | Correct weights, same wiring |
|---|---:|---:|---:|---:|
| 0, ordinary predictor | 50.00% | 50.00% | 50.00% | 50.00% |
| 1 | 50.00% | 58.11% | 41.89% | 64.06% |
| 2 | 50.00% | 63.38% | 36.62% | 72.27% |
| 4 | 50.00% | 61.72% | 38.28% | 71.48% |
| 8 | 50.00% | 60.16% | 39.84% | 71.48% |
| 16, includes informative examples | 52.54% | 54.79% | 52.25% | 56.35% |

Before a target observation, [the ordinary forecast](serna/concept_learning.py) returns the native prior unconditionally. The maximum difference in those logits between memory conditions was exactly zero. Reading the local matrices directly via the existing `core=False` diagnostic gave 65.23% on new inlets and 74.41% on unchanged wiring at that same point. These diagnostic scores describe information present in memory. The normal predictor never used it on that first decision. Accuracy also fell after the informative examples arrived. The experiment did not isolate the cause of that decline.

## Does Serena follow the new inlets?

The main test leaves one possible shortcut. On disagreeing inputs the correct response depends only on the mode switch and its learned meaning. A model could use this association even if it never locates the two new inlets.

In a [follow-up intervention](serna/relay_followup.py) we reused the same source lessons and four target observations. We held every other reading fixed and enumerated all 32 combinations of the two working inlets, the mode switch and the two disconnected inlets. These probes were disjoint from the previous inputs. Four backgrounds per layout and two mode conventions produced 8,192 additional predictions per condition. The layouts are still the same 32 independent units.

| Connected model | Correct active output | All eight settings correct | Decision changes when a working inlet flips | When an unused inlet flips |
|---|---:|---:|---:|---:|
| Same wiring | 76.92% | 256/1,024 | 37.84% | 15.58% |
| Moved inlets | 61.00% | 9/1,024 | 22.73% | 29.59% |
| Moved, fitter and library disabled | 61.15% | 20/1,024 | 27.95% | 26.07% |
| Empty memory | 60.77% | 27/1,024 | 30.03% | 23.14% |
| Ideal rule | 100% | 1,024/1,024 | 50% | 0% |

The eight-setting score requires a correct prediction for every combination of working inputs and mode, at fixed background and unused inputs. In the moved condition the unused sensors were previously relevant. The connected writer responded to those old controls more often than to current ones. The table with up to three inputs had a similar failure, responding to obsolete sensors 46.04% of the time and to current ones 3.03%. The additional connections did not establish reliable reuse of the rule under a new assignment.

Comparing the connected writer with the same writer starting empty, the carried lesson added 388 correct decisions on disagreeing inputs (2,436 vs 2,048) and cost 369 on agreeing inputs (2,561 vs 2,930). The net was **19 extra correct predictions out of 8,192**. The paired 95% interval for the difference of +0.23 percentage points was −1.67 to +2.06 points. With the same wiring the advantage was +16.15 points (+12.54 to +19.96). These follow-up comparisons are exploratory.

## Reproduction

The active parent was `9e8da6451d5c`. Each run reopened it independently in memory. The matched base and connected conditions used the [same paired-practice overlays](SERENA_UNCAPPED.md) from the preceding experiment. The writer hashes and parent tensor versions were checked across the exam. The four seeds were 636701, 636703, 636707 and 636719. GPU execution emitted a CUDA cumulative sum nondeterminism warning. Equivalent reordered conditions differed slightly in raw logits but never crossed a decision boundary in the duplicate checks.

The full plan, forecasts and grades are under `D:\Skynet-Training\serena-relay-20261213`. To reproduce in WSL, choose an unused directory.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
out="$store/serena-relay-reproduction"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m serna.relay_exam --base "$store/serena-meta-base-20261212" \
  --overlays "$store/serena-uncapped-20261213/paired" --output "$out"
python -m serna.relay_report "$out"
python -m serna.relay_followup --base "$store/serena-meta-base-20261212" \
  --overlays "$store/serena-uncapped-20261213/paired" --output "$out"
```
