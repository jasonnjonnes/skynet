# Can Serena tell which experiment will help?

**Yes, on clean circuit worlds.** Changing only how Serena chooses the next readings improved exact prediction from 52.32% to 64.07%. With the same four-move budget it beat random exploration and a programmed uncertainty rule on all three saved learners. The advantage over uncertainty disappeared with noisy measurements or changing rules.

## Results after four choices

Each cell is the percentage of previously unseen queries for which all twelve devices were predicted correctly. Each condition contains 55,296 distinct queries, repeated for the same three learners. Compare these rows within this run. The earlier study used different worlds.

| Selection policy or predictor | Clean | 5% bit errors | Hidden rule change |
|---|---:|---:|---:|
| Original learned drive | 52.32% | 28.48% | 16.71% |
| Random choices | 56.02% | 26.06% | 14.83% |
| Programmed uncertainty | 60.24% | 34.59% | 16.45% |
| New estimate per candidate | 63.63% | 28.25% | 15.06% |
| New estimate with ranking loss | 64.07% | 32.09% | 15.36% |
| Exact lookup, copy on miss | 29.84% | 29.84% | 29.84% |
| Nearest neighbor | 40.77% | 28.12% | 23.09% |
| Learned two-input table | 65.70% | 23.76% | 16.68% |

The table gives clean paired differences for the ranked policy in percentage points with 95% intervals.

| Compared with | Difference | Interval |
|---|---:|---:|
| Original learned drive | +11.75 | +10.74 to +12.72 |
| Random choices | +8.06 | +6.76 to +9.57 |
| Programmed uncertainty | +3.84 | +3.09 to +4.60 |
| New estimate per candidate | +0.44 | −0.17 to +1.02 |
| Learned two-input table | −1.63 | −3.21 to +0.05 |

The original-to-ranked clean gains were +9.00, +10.43 and +15.83 points for seeds 7, 19 and 41. Most of the improvement also occurred when fitting candidate values individually. The new training data, features and whole-state target changed together. The comparison isolates the extra pairwise term only between the two new policies. With noise, the ranked policy's gain over the original came from seed 41. Seeds 7 and 19 each slipped slightly. After an unannounced change the ranked policy lost 1.35 points to the original. With so little evidence of the new rule, even copying the input beat every active policy.

## Did the choices have value?

At the first decision, the original policy ranked pairs of moves correctly 47.00% of the time, uncertainty 59.47%, pointwise fitting 62.17% and ranking 62.98%. The estimated gain from choosing uniformly among the sixteen moves was 5.34 points. Actual average gains from the first chosen move were 4.02 points for the original, 6.64 for uncertainty, 8.14 for pointwise fitting and 8.30 for ranking. Selecting the best move with hindsight would have gained 14.56 points. The ranked policy chose a best move, allowing ties, in 16.36% of decisions.

The ranked policy still took all four available moves in 3,887 of 3,888 cases across seeds and conditions. It stopped after one in a rule-change case. This is evidence of better experiment selection at a fixed budget. It does not show a useful sense of when to stop or self-directed generation of goals.

## Transfer and stability

On 6,502 clean pairs where one changed input required a different effect, the fraction getting both right rose from 30.75% to 45.12%. On unfamiliar conjunction pairs it rose from 9.88% to 12.51%, below random selection at 13.47% and the rule table at 21.50%. Most of the improvement came from familiar types of rule.

Among 41,132 correct clean predictions after the initial readings, the original retained 75.15% after four additional choices. The ranked policy retained 79.25%, losing 8,533 but gaining 73,691. These counts concern the learner's evolving predictions on the current task. All predictions from the separate preserved slow-memory copy remained identical. This last check verifies that forks were isolated. The frozen writer and core were never asked to consolidate new skills during this policy-only trial.

## Scope

The [joint experiment](SERENA_JOINT.md) found that Serena's original exploratory choices trailed random ones. The original drive estimated improvements in mean log probability from a single sampled observation. The exam gave credit only if all twelve outputs were correct. It also gave the programmed uncertainty rule access to the full forecast while the drive used summaries from the writer.

Here we isolate that decision. The three six-cycle joint learners retain their own regional patches, concept banks, communication weights and writers. Only the [new inquiry heads](serna/world_value.py) train. All changes are local to the experiment. The archive and default chat model stay unchanged.

## How the comparison works

1. For each seed (7, 19 and 41), the [practice runner](serna/world_value_train.py) generates 24 batches of 32 episodes. Each pair of episodes represents the same hidden law under a different sensor permutation and independent examples. Practice covers switches, parity, majority, noisy readings and some entirely random outcomes. The new exam's conjunction rule remains absent from practice.
2. Each episode begins with four observed transitions and includes four decision points. At each decision point, eight alternatives start from independent copies of the same state, including regional recurrence, fast and slow memory, and confidence counts. Each alternative reveals only its own outcome. Its target is the change in whole-state accuracy on the same 32 separate practice probes. The continuing path alternates across rows between random ordering and low confidence. No path is selected using those probe grades.
3. That gives 3,072 decision sets and 24,576 simulated moves per seed. Both new policies use the same initialization, inputs, minibatches and 16 optimization passes. They see features derived from the current predictions, the learned concept contribution and the writer's state. The pointwise policy estimates each move's absolute improvement. The ranked policy adds a pairwise loss weighted by the cost of reversing two choices. Both charge 0.001 accuracy units for a reading when deciding whether to stop.
4. The [exam](serna/world_value_exam.py) uses 18 new worlds at offset 45000, six per family, with 24 buttons, 4,096 states and 128 unseen questions per button. The primary comparison is clean exact accuracy after four initial and four chosen readings against the previous policy. The two learned variants, original policy, random and uncertainty each choose from 16 candidates without replacement, reconsidering after every outcome. The tables see the precise eight observations chosen by the ranked policy. With only eight observations a last-eight table equals the full table.
5. The noise condition flips each observed output bit with 5% probability. In the rule-change condition the old rule lasts for four to seven actual observations per button, independent of candidate ordering. The learner never sees the switch time. The current rule determines the graded answers.
6. In the clean panel the evaluator also replays all 16 possible first moves independently **after** the choices are saved in that batch. The [grader](serna/world_value_score.py) waits for every seed's predictions to be locked. It compares estimated and observed gains. For each decision, it scores the ordering of pairs with unequal realized gains and gives half credit for a predicted tie. Results average over buttons, worlds and seeds. Descriptive 95% intervals resample paired worlds within families, conditional on the three learners.

## Reproduce

From the project in WSL with the existing GPU environment and six-cycle archive, use a fresh directory. The reported run lives at `D:\Skynet-Training\serena-inquiry-value`.

```bash
set -e
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
R="$D/inquiry-$(date +%s)"
python -m serna.world_value_train --source "$D/serena-joint-six" --store "$R" --exam
python -m serna.world_value_score --store "$R"
python -m unittest discover -s tests
```

For opt-in use on the corresponding restored joint learner, assign `net.inquiry_value = load_policy(root, seed, "ranked", device)` using [the policy loader](serna/world_value_exam.py). Calling `net.investigate` then uses the trained estimates and can decline further moves. Delete that attribute to return to the original drive.
