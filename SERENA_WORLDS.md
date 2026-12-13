# Serena learns transition rules in small worlds

**Result.** An offline-trained writer transferred to fresh worlds with empty memory. After one example of every transition, three- and four-action predictions rose from 24.14% with an untrained writer to 98.74% after four sleep cycles. A discrete transition table reached 100%. The trained writer still needed essentially complete evidence. Performance plateaued after the second cycle.

This is an opt-in experiment attached to the custom regional model. The 2.75B checkpoint and chat defaults are unchanged. These are structured state and action sequences. They do not test conversation or the ability to extract a graph from prose.

## How the system works

1. **Perception.** The actual regional checkpoint with the `serena-events-30m/trained` overlay processed 186 distinct location and action names. Each name was a separate speech event from a clean state. We pooled valid tokens, centered on training vocabulary only, projected to 48 dimensions with a fixed random matrix and normalized. The model can see six possible locations and three actions in each world. We cache their vectors to keep the experiments small. The learner never receives a transition table, rule family or correct intermediate state during a prediction.
2. **Online learning.** The 1,608-parameter neural writer sees an action bound to a state, its current prediction, the next observed state, and memory and interference signals. A shared neural network produces both factors of a bounded rank-one edit to a 48 by 48 fast-weight matrix. An additional 48 by 48 trace records previous keys. The binding operation, trace update and low-rank structure are programmed. The neural network learns the edit. Online inference and edits require no backpropagation.
3. **Recurrent prediction.** Each imagined state becomes the input to the next action. A step can take up to three rounds to settle against the current sensory vocabulary. The system stops revising a row at high confidence, negligible change or zero evidence. Scores measure the final location. The entire action sequence is supplied, with no teacher-forced intermediate answers. This is recurrent planning over latent states, separate from Serena's original token reasoning loop.
4. **Sleep.** Replay trains only the writer with backpropagation through the edits. A JEPA-inspired objective predicts detached sensory vectors. It combines one-action recall after 3, 6, 12 and 18 observations with a two-action forecast after a complete experience. The fixed encoder supplies the targets. The learner never trains on three- or four-action questions. Replay periods are scheduled for a controlled comparison. The update is kept only if prediction error improves on 72 separate guard worlds. A rejection restores both writer and optimizer.
5. **Transplant.** A separate process restores each writer onto the same frozen sensory representation and starts every row with empty weights and trace. No optimizer, training episode, prior action state or learned world table comes along. This tests whether a better writer can learn in a new world. The writer does not redesign its own architecture or its offline optimizer.

## Controlled test

Each of three independent fits (7, 19, 41) trained on 2,496 procedural worlds using 24 per batch and 8, 16, 32 and 48 further updates in consecutive sleep cycles. Each generation has a larger cumulative training budget. All twelve writer updates passed the guard. A separately tuned delta-rule gain got the same experiences and update counts. Wall-clock cost varies across algorithms.

Training used independent permutation and single-cycle rules. Testing used 48 worlds apiece with reversible pairings, many-to-one transitions, and boundaries on a small grid. The simulator randomizes location and action labels. Evaluation excludes training and guard tables, uses disjoint vocabulary and physically calls reset and step for each intervention. The planned primary test uses exhaustive sequences of lengths three and four. Raw results and the plan fixed before this evaluation are in `D:/Skynet-Training/serena-worlds/`.

| Writer or control | Mean across budgets | All 18 transitions seen | First sampled budget at 80% |
| --- | ---: | ---: | ---: |
| Untrained writer | 21.56% | 24.14% | Never |
| Sleep 1 | 41.82% | 84.93% | 18 |
| Sleep 2 | 44.67% | 97.55% | 18 |
| Sleep 3 | 44.84% | 98.77% | 18 |
| Sleep 4 | 44.86% | 98.74% | 18 |
| No writes | 16.67% | 16.67% | Never |
| Additive associations | 39.90% | 78.47% | Never |
| Fixed delta | 37.94% | 70.36% | Never |
| Learned delta gain | 39.03% | 75.22% | Never |
| Recursive least squares | 45.12% | 100.00% rounded | 18 |
| Transition table | 46.25% | 100% | 18 |

| Observations | 0 | 3 | 6 | 9 | 12 | 15 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final writer | 16.7% | 22.1% | 26.9% | 34.7% | 47.8% | 67.1% | 98.7% |
| Paths fully covered by observations | 0% | 0.5% | 3.1% | 10.6% | 26.5% | 53.5% | 100% |
| Transition table | 16.7% | 24.1% | 29.6% | 37.1% | 48.8% | 67.6% | 100% |

At 12 observations, the final writer scored 99.93% on paths with complete evidence and 28.97% on paths missing at least one transition. The table propagates known destinations and distributes probability uniformly for missing transitions. Ties in every method receive uniform fractional credit. In the JSON, a conditional score with zero eligible paths is a placeholder zero.

We weight both path lengths and all budgets equally. The final writer gained 3.04 percentage points over generation one (95% paired interval 2.51 to 3.59). It trailed the transition table by 1.39 points (0.74 to 2.08). The difference from generation three was 0.02 points (interval -0.05 to 0.10). Intervals resample worlds within family after averaging over the seeds. The three families are fixed. The many paths through one world are not independent experiments.

### Which components mattered?

- Starting every imagined step back at the original location reduced complete-evidence accuracy to 35.19%. The predicted intermediate state matters. Using just one settling round scored 98.44% and slightly improved the mean across budgets. Extra refinement has no clear advantage here.
- Substituting static embeddings reached 99.05% at full coverage. The experiment does not establish an advantage from the larger regional model. Mixing observation outcomes between worlds reduced final accuracy to 15.61%.
- After a second complete world with disjoint names and no reset, accuracy on the first fell from 98.74% to 93.37%. Accuracy on the second was 96.61%. Recursive least squares retained 99.81% on the first.
- After changing one observed transition, the final writer answered 94.36% of affected two-action questions correctly and 98.81% of unaffected questions. The least-squares rule averaged conflicting observations and scored 44.47% on the affected subset. A table that replaces the old entry can solve this deterministic change exactly.

## Exploration without resets

In 96 additional worlds, the learner starts once and must go where its action takes it. It can select any of three actions. The curiosity policy chooses the action whose predicted destination has highest entropy. This choice policy is programmed, and the writer supplies learned predictions. Scores cover all starts in the world, including those unreachable from the current position.

| Policy | 6 steps | 12 steps | 18 steps | 30 steps | 48 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random actions | 30.5% | 42.2% | 50.2% | 62.8% | 66.0% |
| Uncertainty-guided actions | 34.4% | 55.4% | 69.7% | 75.5% | 69.3% |

The uncertainty policy found 12.27 distinct transitions after 18 moves versus 9.61 at random. By 48 steps it found 13.67, yet its score had deteriorated. This raised the possibility that repeated writes interfered with memory.

### Follow-up after discovering interference

A separate copy of each generation-four writer received 48 further sleep updates on 1,152 new training worlds per seed, including repeated visits and occasional changes in the destination. It learned from the observed consequences without receiving change flags. We required lower repeat loss and no more than a 15% increase in ordinary guard loss. All three copies passed.

We then used 96 further worlds. For the first three conditions the same recorded journeys eliminate exploration differences. The last condition lets the updated writer choose a new path from the same starting point.

| Condition | 18 moves | 30 moves | 48 moves |
| --- | ---: | ---: | ---: |
| Original writer | 68.09% | 74.43% | 68.03% |
| Original plus an explicit table skipping duplicate observations | 68.21% | 78.72% | 80.78% |
| Updated writer, original paths | 68.34% | 78.55% | 80.73% |
| Updated writer choosing its own paths | 66.84% | 75.79% | 76.51% |

On matched journeys, the 48-step gain was 12.70 percentage points (paired 95% interval 11.61 to 13.83 across worlds). One seed accounted for most of it. Across the three seeds, the original scored 81.6%, 81.6% and 40.9%, compared with 82.0%, 82.0% and 78.2% after extra sleep. The explicit duplicate filter matched the benefit on stationary worlds. The result supports improved stability. These data do not establish an advantage over dedicated duplicate detection or faster learning across generations.

### Restart check

We repeated the updated writer's autonomous journeys, saved the 2,304 fast weights per world and the sensory codebooks, and terminated the process. A fresh process predicted endpoints with just those tensors. It loaded no writer parameters, trace, previous answers, trajectories, or transition rules. A third process checked hashes and graded the predictions. Every probability tensor matched its pre-restart counterpart byte for byte. The three-seed mean was 76.51%, compared with 16.67% with the fast weights cleared. This tests retrieval. Resuming online updates would also require the writer and its trace.

## Reproduce

The simulator alone can be explored with `python -m serna.latent_world --family grid --seed 17`. Enter an action number from 0 to 2. That console exposes the environment for manual inspection.

For the full experiment run these commands from the repository root under WSL with the GPU environment active. The regional checkpoint and the local sensor and adaptive artifacts in the commands are required. The new directory keeps results separate. Each stage writes new files and refuses to replace existing results.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/world-repeat-XXXXXX")
python -m serna.world_sensor --store "$P" \
    --cache "$D/serena-short-trials/clean.safetensors" \
    --adaptive "$D/serena-two-facts/adaptive"
for stage in world_sleep world_exam world_report world_walk world_revisit world_followup
do
    python -m "serna.$stage" --store "$P"
done
for stage in write read grade
do
    python -m serna.world_restart "$stage" --store "$P"
done
python -m unittest discover -s tests
```

The original experiment is in `D:/Skynet-Training/serena-worlds/`. Main outputs include `training.json`, `report.json`, `walk.json`, `repeat-training.json`, `repeat-walk.json` and `restart.json`. The `learned-<seed>-4.safetensors` files are the primary final writers. The `repeat-<seed>.safetensors` files are the follow-up branch. Neither is installed as the default. The software suite passed 204 tests. The restart stages were run and verified separately.
