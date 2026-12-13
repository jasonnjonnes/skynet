# Reusing a relationship under new inputs

**Archived experiment.** The [active hybrid](SERENA_BASE.md) and the [separate pathway experiment](SERENA_PATHWAYS.md) exclude this transfer extension. The first GPU experiment shows useful transfer of a small binary relationship across different sensor layouts. **The programmed matching procedure explains the measured improvement.** The trained controls and the group pathways have yet to show an additional accuracy benefit on this test.

## What was built

* [Group communication](serna/custom.py) connects the eight groups in each of six regions to groups in other regions, allowing 1,920 directed connections. The first exchange in each block can modulate the second. Signed feedback on recently active connections updates a bounded temporary matrix shared across blocks. A fresh chat clears these connections. A resumed chat preserves them. No task label selects a route.
* [Role extraction](serna/transfer.py) takes observed input and output states. It estimates local weights from prediction errors using the model's existing constant, individual-input and pair-product features. The source representation keeps a four-weight projection and reliability per output. Original sensor indices are discarded as assignments for the next task. The basis, fitting procedure and competition between assignments are explicit engineering assumptions.
* [Structural recall](serna/world_learner.py) tries both orders of each pair against all eligible target outputs. A neural network estimates how much to use the competing predictions given their fit, uncertainty, the writer's recent state and local context. The resulting forecast reaches the neural verifier before the next outcome. A useful match can also reinstate part of the earlier pattern of group communication.
* **Error and curiosity.** When a new observation arrives, the learner compares its prediction loss with and without the proposed relation at the same local state. Negative feedback reduces trust. Disagreement among plausible mappings changes inquiry scores before the outcome is available. This local comparison does not reconstruct an entire alternative history.
* [Real lessons](serna/concept_learning.py) can add compressed relationships and pathways to the checkpoint, up to 24 episodes. Ordinary fresh investigations consider candidates from this bank. The explicit `net.transfer_from(source)` method tests a specified former experience in isolation. It clears transient state and both local weight matrices. Neither method copies the source transcript or the exam answers.
* [Sleep](serna/transfer_sleep.py) trains the transfer controls and shared hybrid writer on paired synthetic experiences and, when available, two successive committed lessons. It evaluates earlier proposals on separate later practice observations and penalizes harmful reuse. The live path requires no gradients. The offline fit used for the initial comparison froze the writer and core, trained the 1,108 new parameters for 48 updates on 240 distinct target tasks with five source conditions each, then saved before the exam. No practice episode populated the new bank.

The general group dynamics run in the regional core, including chat. The explicit relationship extractor and the cross-task objective operate on signed sensor observations. This work has not established transfer from ordinary text into another subject or demonstrated autonomous recursive improvement.

## Paired GPU exam

The [exam](serna/transfer_exam.py) reopened the saved 2.75B generation. Each of four seeds supplied ten independent targets with 24 hidden questions apiece. A complete prediction had to get all 12 outputs correct. There were 40 unique targets. Repeated conditions, observation budgets and questions are paired measurements.

Every source supplied 24 observations. The test used the same target readings, questions and correct outcomes under each source condition. The three changing outputs in each target shared an operator. The five families were single-input switches, parity, conjunction, disjunction and implication. Practice and exam used distinct input pools but the same families. The learner received no operator names, role mappings, conditions or exam labels.

| Condition | Early mean | After 4 | After 8 | After 16 |
|---|---:|---:|---:|---:|
| Parent hybrid | 19.04% | 16.46% | 42.92% | 78.02% |
| Group pathways alone | 19.04% | 16.46% | 42.92% | 78.02% |
| Same relation, all roles moved | 29.48% | 30.73% | 66.67% | 95.31% |
| Two of three relations retained | 28.72% | 28.13% | 66.04% | 95.10% |
| Same inputs, wrong relation | 17.81% | 14.58% | 40.00% | 78.02% |
| Unrelated source | 17.76% | 14.58% | 39.79% | 78.02% |
| Shuffled source outcomes | 19.48% | 17.19% | 43.54% | 78.54% |
| Relevant relation, neural controls zeroed | 29.61% | 30.83% | 67.08% | 95.42% |
| Relevant relation, group links disabled | 29.48% | 30.73% | 66.67% | 95.31% |
| Exact input lookup | 11.77% | 11.77% | 11.77% | 11.77% |

Early mean averages exact accuracy after 1, 2, 4 and 8 readings. A relevant relation beat the parent on 38 of 40 targets. The mean difference was +10.44 percentage points with a paired standard error of 1.10 points across target worlds. Gains were positive on all four seeds. Earlier material can interfere when the relation is wrong. During five separate inquiry checks the disagreement signal changed the top choice once. Disabling group connections changed internal state but produced no early exact-score differences. Zeroing the neural controls retained the formulas, signed feedback and matching. Exact lookup had no matching query by design, so its fallback was to predict no change.

The paired exam supplies one prior experience at a time, including misleading ones. Rechecking a preserved source stream verified isolation only. Language reproduced the previous 502/1,024 next-token answers and mean negative log likelihood of 2.368147. These are separate measurements.

## Automatic recall with competing prior tasks

A [second GPU test](serna/transfer_library_exam.py) formed a private bank from 24 previous tasks before generating 40 more targets. These targets came from new seeds. Nothing identified a matching source. This test used the normal `net.empty` recall path. On the 12-bit model, up to 24 individual source components are shortlisted from the bank based on reliability and recency. Current observations weigh those candidates across possible assignments. The preexisting world memory and skill library remained available to all arms.

| Automatic recall | Early mean | After 4 | After 8 | After 16 |
|---|---:|---:|---:|---:|
| Without relationship bank | 19.14% | 17.40% | 43.85% | 76.35% |
| Learned controls | 23.70% | 21.98% | 55.52% | 94.79% |
| Same formulas, neural controls zeroed | 23.62% | 21.77% | 55.52% | 94.58% |

Early exact accuracy rose by 4.56 percentage points. It improved on 31 tasks, fell on six and tied on three. The learned controls beat the fixed control by 0.08 points, with six wins, five losses and 29 ties. Each comparison counts the number of fully correct answers over the 96 early predictions per task. This avoids counting a rounding difference as a win. All arms in this test use the same family of small binary operations, so the learner can exploit repeated structure. These numbers do not measure transfer across arbitrary subjects.

The archived checkpoint contains no test tasks. The model only publishes a relationship profile from real committed lessons. Controlled evaluations build private source banks and discard them. The legacy hybrid generation remains intact.

## What happened after learning and sleep

On a disposable GPU copy, we committed two actual lessons, restarted each investigation with eight readings and scored 24 unseen questions per task. Before the second commit, after it and after joint sleep, the first task scored 14/24 and the second scored 12/24. Sleep replayed the two lessons and changed all 1,108 transfer parameters. This single pair confirms that feedback reaches the weights. Its scores provide no evidence that sleep improved future learning.

A separate Studio check resumed a GPU conversation and processed another message with its group links intact. Restoring the subconscious state now accepts a saved bfloat16 value and widens it exactly to float32. A fresh conversation starts without the previous temporary links. The integration report is `serena-transfer-check-20261213.live.json`.

## Reproduction

From the repository in WSL, use fresh output paths. The build command trains the extension and does not select it. The evaluation runs the paired exam. With `--exercise`, it also tests automatic recall and checks actual commits and joint sleep on a disposable copy. Adding `--activate` selects the verified, unmodified on-disk generation after the checks if the parent remains current and the transfer comparisons show a net benefit.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
parent="$store/serena-meta-base-20261212"
child="$store/transfer-reproduction"
python -m serna.transfer_build --parent "$parent" --output "$child"
python -m serna.transfer_check --base "$child" --output "$child.json" --exercise
```

For normal use, `base.learn(...)` and `base.consolidate(...)` publish observed source skills. `base.investigate(...)` starts a fresh session and considers eligible skills automatically. Use `base.save(new_directory)` to keep actual learning. The learner can still start from the parent checkpoint for a controlled comparison.

The full checkpoint is `D:\Skynet-Training\serena-transfer-base-20261213`. Its identity begins with `e000bd8863e7`. The paired and automatic reports are `serena-transfer-check-20261213.json` and `serena-transfer-check-20261213.bank.json` in the training directory. The [research note](SERENA_TRANSFER_RESEARCH.md) records the motivating evidence and original hypothesis.
