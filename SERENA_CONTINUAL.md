# Does Serena learn faster after sleep?

These results describe the archived run before [neural confidence feedback](SERENA_NEURAL_VERIFIER.md). The current training command uses the new verifier. The archived predictions and scores remain unchanged.

**Yes on the circuit tasks, with diminishing returns.** Six more cycles improved accuracy after eight observations from 63.64% to 67.36%. The updated learner beat a fitted two-input table by 2.48 percentage points across the mixed set of clean worlds. Most of the benefit also appeared when the choice policy stayed fixed. Transfer to unfamiliar rules remains weak. The [text pilot](#text-adaptation-pilot) found no reliable gain on new documents.

## Results

The primary score averages exact predictions across budgets of four through eight observations. Using the updated policy beat keeping the original policy by **0.37 percentage points** at cycle six. The paired 95% interval across worlds was +0.12 to +0.65. Differences for the three training seeds were +0.51, +0.64 and −0.04 points. The interval conditions on those seeds. A new set of training runs could give a different result.

| Sleep cycles | Updated policy, primary | Fixed policy, primary | Updated policy after eight observations |
|---:|---:|---:|---:|
| 0 | 42.22% | 42.22% | 63.64% |
| 1 | 43.43% | 43.26% | 66.27% |
| 2 | 43.74% | 43.67% | 66.41% |
| 3 | 44.17% | 43.98% | 66.79% |
| 4 | 44.15% | 44.10% | 66.26% |
| 5 | 44.31% | 44.26% | 66.55% |
| 6 | 44.81% | 44.44% | 67.36% |

The first three cycles added 1.95 points on the primary score. The last three added 0.64. All three seeds gained less in the second half. The dip at cycle four recovered, but this run gives no evidence that successive improvements are accelerating.

### Which part helped?

| Test | Start | Fixed policy | Updated policy |
|---|---:|---:|---:|
| Clean, four common observations | 24.24% | 26.06% | 25.97% |
| Clean, four common and four chosen | 63.64% | 66.92% | 67.36% |
| Clean, eight identical observations | 54.63% | 57.68% | 57.53% |
| Clean, sixteen identical observations | 81.82% | 81.98% | 81.98% |
| Both answers correct when a one-bit change matters, eight active observations | 47.13% | 51.51% | 53.89% |
| Same paired test on unfamiliar conjunctions | 10.97% | 11.52% | 13.82% |
| Noisy, eight active observations | 30.35% | 31.15% | 31.71% |
| Hidden rule change, eight active observations | 14.96% | 14.55% | 14.69% |

Both branches learned more from identical short sequences than at the start. When the evidence was fixed, using the updated policy during practice added no advantage. It trailed the control by 0.08 points on the four-to-eight average. At eight active observations its lead was 0.43 points (−0.27 to +1.25). The evidence for an extra benefit is strongest for **choosing** observations across the shorter budgets.

The [audit](serna/continual_audit.py) verified all 36 policy snapshots. Practice choices were identical in cycle one. By cycle six, the branches collected different sets of observations in 957 of 1,296 clean test episodes (73.84%). The updated policy used all four moves in all 3,888 final episodes across clean, noise and changing rules. The experiment shows directed selection among offered actions. It provides no evidence of useful stopping or independent goal formation.

### Where the table wins

These controls received the exact eight observations chosen by the final updated learner.

| Predictor | All clean | Switch | Parity | Unfamiliar conjunction |
|---|---:|---:|---:|---:|
| Fitted two-input table | 64.88% | 82.85% | 60.33% | 51.46% |
| Serena | 67.36% | 84.13% | 79.80% | 38.13% |

The overall advantage over the fitted table was positive for all three seeds, with a paired interval of +1.55 to +3.60 points. At the start the learner trailed a table fitted to its initial selections by 1.54 points. The fixed-policy branch also beat its own table by 2.77 points at the end. Exact lookup with a copy fallback reached 29.28% and nearest neighbor reached 40.54% on the updated learner's selections.

The lead comes mainly from parity, which has a natural representation in the supplied pairwise products. On the harder paired conjunctions, Serena scored 13.82% and the table scored 27.54%. The improvement over Serena's own starting point on that test was +2.85 points (−0.26 to +6.13). This leaves transfer unresolved.

### Retention and recovery

Across the three seeds, rereading the original saved memories at cycle six lost 35 of 104,260 originally correct answers and gained 32. The worst net decline was nine answers at cycle four. The live learner changed much more. After eight active observations it lost 16,963 previously correct answers and gained 23,122 for a net increase of 6,159. This includes the effect of different observations. Compatibility with an archived memory and stability of live answers are distinct outcomes.

The three updated endpoints differed from their respective starts at 941,668, 997,054 and 1,243,445 core weights across all 16 layers. Final scores on the 957-token language check changed by −1, +1 and 0 correct answers. All six experimental branches restored the original checkpoint in memory. No trial weights were promoted to chat.

## What changed

The [previous experiment](SERENA_INQUIRY.md) improved how Serena selected observations while the writer stayed fixed. This time the writer, concept bank, regional communication and choice policy all learned during sleep. We tested whether using each new choice policy improved the **next** round of learning.

Each run starts from the same saved regional checkpoint, plus the corresponding [six-cycle learner](SERENA_JOINT.md) and ranked choice policy for seeds 7, 19 and 41. Every seed has two branches.

* **Updated policy** uses the new weights for choosing experiments after each sleep cycle.
* **Fixed policy** trains a copy at the same cost and keeps using the original policy weights. Its writer and regional inputs can still change, so its decisions can change over time.

Both receive the same practice problems, observation budgets and number of optimizer steps. Choices and hence observations can diverge after the first cycle. Each new world starts with empty task memory. The underlying learner can carry changes across cycles. All experimental writes stay local to each branch.

GPU repeatability has limits. After the first cycle, before a different policy could affect practice, the branches edited the same paths. For seeds 7, 19 and 41, respectively, 7, 2 and 7 scalar values on those paths differed between branches. The largest absolute difference was 0.000244. Tiny differences in the trained networks can also affect later choices. These comparisons include that variability.

## How practice works

1. The [runner](serna/continual_trial.py) makes two batches of 24 practice episodes per cycle. Each hidden law appears twice with different sensor labels and inputs. Practice includes single switches, parity, majority, noise and random distractors. The hidden conjunctions used to test transfer are absent.
2. Each episode begins with four observations. Serena picks four more, one at a time, from 16 candidates and receives another eight common observations. The [writer](serna/world_development.py) learns from forecasts on 32 separate practice questions. A consistency loss uses the known relabeling of practice sensors. No correct wiring is supplied.
3. The [choice policy](serna/continual_sleep.py) commits before seeing the outcome. During practice, six private copies of the current state try the chosen move and five available alternatives. Each copy earns the change in its fraction of completely correct forecasts. Only the chosen observation enters the continuing state. Sleep fits the values and relative ordering of alternatives with six minibatches of up to 96 decisions from the latest three cycles.
4. The writer proposes bounded edits to as many as eight neuron paths per layer in each of language, memory, reasoning and prediction. The regional subconscious and monitor weights stay protected. The separate neural writer trains during sleep. The [review](serna/development.py) can tolerate temporary regression. A three-cycle score from a separate development panel reaches the writer's critic starting in cycle four. A sustained ten-point retention decline for three checks triggers isolation.

The regional passes and online observations run without backpropagation. Sleep still uses gradients to train the small networks and estimate directions for the regional edits. The world representation provides sensor values and pair products directly alongside a learned regional correction. A good result can come from that structure and the small writer. This experiment measures their combined behavior.

## How we graded it

The [exam](serna/continual_exam.py) uses 18 fresh worlds, six per rule family, at offset 54000. Each has 24 buttons and 128 unseen questions per button. All 12 outputs must be correct. The same 55,296 questions are repeated at each checkpoint with reset state and no answer feedback. The [independent grader](serna/continual_score.py) waits until all predictions are saved. Intervals resample paired whole worlds within families 10,000 times, conditional on the three seeds.

The primary score is the difference between branches at cycle six in mean clean accuracy across 4, 5, 6, 7 and 8 observations. This rewards learning earlier. We also report how much the score changes from cycle zero and whether later cycles improve faster. We use the prefix up to the first voluntary stop for an additional measure of selective exploration.

* The fixed sequence gives every learner identical observations, testing what changes when the learner cannot pick its own evidence.
* A harder check requires both predictions to be right when changing a single input changes the true effect. A separate breakdown covers unfamiliar conjunctions.
* The exact lookup, nearest neighbor and fitted two-input table use the same eight observations selected by the learner they accompany. The exact lookup copies the input on a miss. The table searches the input pairs from observations.
* The noise condition flips 5% of observed output bits in expectation. The changing-rule condition replaces the hidden law after four to seven observations per button. All graded answers use the new law.
* The retention check reads the original slow memory with each new sensory encoding and zero context. This tests compatibility with an old saved memory. The live learner's newly acquired and lost answers are counted separately.

## Text adaptation pilot

**The writer and AdamW tied on next-token accuracy. Leaving the model alone scored slightly higher.** These are averages over the three endpoints. Lower negative log likelihood (NLL) means more probability assigned to the actual next token.

| Method | New document accuracy | New document NLL | Continuation accuracy | Continuation NLL |
|---|---:|---:|---:|---:|
| No update | 45.35% | 2.640774 | 31.38% | 3.213532 |
| Online writer | 45.28% | 2.640822 | 31.32% | 3.213202 |
| Consolidated writer memory only | 45.28% | 2.640912 | 31.32% | 3.213319 |
| Backpropagation with AdamW | 45.28% | 2.641180 | 31.32% | 3.213531 |

The writer gave the continuations slightly more probability, with a mean gain of 0.00033 nats per token. On new documents, all three seed-specific 95% intervals for the writer's gain over no update include zero. The no-update model scored 65.36% on story openings and 25.33% on general prose. This measures next-token prediction on a small sample. It gives little information about conversation.

The [pilot](serna/continual_language.py) gives each updated-policy endpoint the same 512 tokens from 16 training documents, alternating stories and general prose. Each method starts with zero edits and can change 576 coefficients in the final regional block. The writer uses observed next-token errors without backpropagation. AdamW takes 16 gradient steps on 32 tokens each at learning rate 0.01. Both use the same regional basis and norm bound. This matches tokens and adjustable coefficients. Compute and update counts differ.

Each evaluation starts with a fresh recurrent state. It scores 32 validation documents of 32 tokens each, skipping the first 64 documents per source and excluding repeated documents and windows. Another check uses 16 unseen continuations from the practice documents after a 32-token gap. The same documents recur across seeds. They are held out from this adaptation round. The core already has prior language training and many story openings are formulaic.

For a convincing language result we need a control that measurably learns, a writer that improves over no update, and a comparison on new documents with an agreed margin and several independent splits. A tie on an insensitive test would leave that question open. A from-scratch comparison would also need matched random initializations and a standard training baseline with access to the full intended set of weights.

## Reproduce

The saved trial is in `D:\Skynet-Training\serena-continual-six`. From the project directory in WSL, use the existing regional checkpoint, joint run, ranked policies and local text caches. Each invocation needs a fresh output directory.

```bash
set -e
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
R="$D/continual-$(date +%s)"
python -m serna.continual_trial --store "$R" --policies "$D/serena-inquiry-value" --language
python -m serna.continual_score --store "$R"
python -m serna.continual_audit --store "$R"
python -m unittest discover -s tests
```

`plan.json` records the comparison before training. `results.json` holds the paired scores. `audit.json` checks the saved policy weights and counts changed choices. `text-*.json` contains data fingerprints and paired document intervals. The runner checks every touched path during restoration and verifies the original sensory encoding after each branch.
