# Does removing the writer's plasticity ceiling help Serena transfer a lesson?

**The ceiling blocked training in two controls. Removing it restored their gradients. The revised feedback reduced answer bias slightly, but neither intervention demonstrated transfer from lesson memory.** Both comparisons started from the same clean parent. The active base remains unchanged.

## Fresh word-order test

Each of the 24 pairs asks two questions with opposite answers and the same tokens in a different order. Here a tie scores zero. The model does not see the answer choices.

| Condition | Base correct vs opposite | Connected correct vs opposite | Complete pairs, base / connected | Unrestricted hits, base / connected |
|---|---:|---:|---:|---:|
| Previous | 23/48 | 23/48 | 0 / 0 | 0 / 0 |
| Ceiling removed | 23/48 | 23/48 | 0 / 0 | 0 / 0 |
| Paired feedback | 23/48 | 24/48 | 0 / 0 | 0 / 0 |

The one-point difference came from the bath-temperature pair. When a jug of cooler water was poured into a warmer bath, the ceiling-only connected model tied “up” and “down”. The paired connected model favored “down” by 0.03125 logits. It still preferred “down” when the jug was warmer. Both margins were identical with and without the source lesson weights. It got one half right by making the same choice twice.

Across the original and fresh panels combined, the paired connected writer preferred the right answer 49/96 times. It solved both sides of 1/48 pairs, and none of its unrestricted next-token predictions matched the target. Removing lesson memory changed zero of the 96 graded preferences. This test cannot establish whether other abilities improved or regressed.

The next useful control is to give different groups contradictory source lessons with **identical** later questions. Score the correct lesson, swapped lesson and empty memory with weights fixed, then compare the margin shifts. This would directly test whether changing only the learned evidence can change a decision. The present questions often provide enough information to answer without accessing prior lessons.

## Original transfer panel

The extra training signal reduced a preference for one answer regardless of the facts. It did little to improve how the model reacted to the facts themselves. **All six writers made the same 48 choices.** Withholding the source weights or adding a target lesson changed none of those choices. Even on the practice set each writer preferred the right word 30/60 times and solved 0/30 pairs. The validation result was 8/18 for each writer.

| Writer after matched practice | Correct vs opposite | Both correct | Plumbing | Unrestricted hits | Next-token loss |
|---|---:|---:|---:|---:|---:|
| Previous base | 25/48 | 1/24 | 12/24 | 0/48 | 6.04598 |
| Previous connected | 25/48 | 1/24 | 12/24 | 0/48 | 5.97788 |
| Ceiling removed, base | 25/48 | 1/24 | 12/24 | 0/48 | 6.04600 |
| Ceiling removed, connected | 25/48 | 1/24 | 12/24 | 0/48 | 5.97812 |
| Paired feedback, base | 25/48 | 1/24 | 12/24 | 0/48 | 6.04505 |
| Paired feedback, connected | 25/48 | 1/24 | 12/24 | 0/48 | 6.00506 |

For example, Serena encountered two pipes in a row with one blocked, then two independent pipes with one blocked. Both prompts ended in “The water is”. The paired connected model ranked “on” above “off” in both cases, and its unrestricted top token was “ a” both times. It favored “on” on all 24 on/off prompts. There was no demonstration of applying the circuit lesson to pipes.

### What the paired signal learned

For each pair let `a` and `b` be the correct word's logit minus its opposite's logit on the first and second prefixes, respectively. The grader records the mean of `abs(a-b)/2` as fixed preference and `abs(a+b)/2` as the size of the response to the change in facts. The latter ignores whether the change went in the right direction. The reversal loss measures direction. Lower loss is better.

| Connected model on original transfer panel | Fixed preference | Response size | Choice loss | Reversal loss | Effect of carrying source weights |
|---|---:|---:|---:|---:|---:|
| Previous | 1.40004 | 0.09450 | 0.99832 | 0.69912 | 0.00272 |
| Ceiling removed | 1.39924 | 0.09369 | 0.99751 | 0.69833 | 0.00498 |
| Paired feedback | 1.36243 | 0.09346 | 0.98405 | 0.69828 | 0.00214 |

The last column measures the mean absolute difference between the source and cold logit margins on the same questions. The size of the effect is small next to the fixed preference. A zero response to the reversed facts gives a reversal loss of about 0.69315. Neither change beat that reference on this panel. The small improvement in choice loss came with worse full-vocabulary loss. There is no basis here to promote an experimental writer.

## Changes inside the writer

Across 1,515 practice tokens and 48 groups, there were 72,720 local multipliers per run. These are repeated observations of the same groups. They are distinct from the number of parameters trained.

| Training condition | Above 1 | Mean multiplier | Max multiplier | Writer parameters changed |
|---|---:|---:|---:|---:|
| Ceiling removed, base | 72,173 | 1.156 | 2.263 | 8,895 |
| Ceiling removed, connected | 72,109 | 1.154 | 2.263 | 20,607 |
| Paired feedback, base | 72,720 | 1.302 | 2.296 | 8,895 |
| Paired feedback, connected | 72,720 | 1.300 | 2.296 | 20,607 |

The original connected run changed 8,640 of 10,368 inputs from groups to the writer. Both uncapped runs changed 9,792. The newly trainable controls were the learning rate and sensitivity, with 576 inputs each. The remaining 576 feed the expected-gain prediction. Verifier ratings are detached during replay, so this prediction has no direct training loss here. All 1,920 persistent group links changed in each connected run.

The median gradient norm on the direct group inputs was 0.0000113 in the original run, 0.0000377 with the ceiling removed and 0.000000696 after switching objectives. Loss scales differ. Larger plasticity multipliers do not imply that the writer receives more useful information about the task.

## Controls

We used the verified regional metaplastic checkpoint `9e8da6451d5c1761db725792511ed4f21f69cb6f118fb35c07363f92740c9f73`. The capped results come from the [original study](SERENA_GROUP_WRITER.md). The two new comparisons each reset **both** writers to this checkpoint, including the learned plasticity profiles. Each run had a new AdamW optimizer. The base had 9,009 parameters in its writer. The connected writer began with the same 9,009 values plus 1,920 zeroed directed connections and 10,368 zeroed group inputs. The shared language backbone and neural verifier stayed fixed.

[The runner](serna/uncapped_study.py) checks the parent identity, original tensor versions, initial writer hashes, empty new connections, seed, lesson order, observations and update counts. The two initial writer hashes begin with `8a0de93031b0` and `71cb3543f4e1` respectively. It restores the parent even on an exception. None of these experiments changes the active checkpoint. CUDA determinism warnings are allowed. These are single-seed comparisons.

The same ten practice subjects appeared in the same order across runs, with three passes and 30 updates in each run. Each writer saw 1,515 lesson tokens and received feedback on 180 later practice predictions, counting repeats. The learning rate was 0.0025 with zero weight decay. The optimizer's gradient norm limit of 1 is a separate operation and was kept fixed.

## What changed

1. **Ceiling only.** The [writer](serna/metaplastic.py) previously clipped its local plasticity multiplier at 1. The optional uncapped mode passes the raw multiplier to the existing group competition and protection mechanism. The upstream gates still bound it to at most 2.3. The actual synaptic update remains bounded. This comparison kept the original next-token training objective.
2. **Ceiling removed with paired feedback.** After another reset, the [practice step](serna/group_study.py) gave 10% weight to full-vocabulary cross-entropy, 45% to preferring the correct practice word over its opposite and 45% to changing the preference in the right direction when the facts reverse. The last term is the logistic loss on the mean of the two signed logit margins. A constant preference for one answer cancels in that mean. The other terms still penalize mistakes on individual examples. This is additional supervised information about the structure of practice questions. It introduces no answer-selection rule at inference.

In both runs the model independently predicts each shuffled prefix over its 1,024 tokens before the training code uses any labels. Backpropagation trains the writer on practice outcomes. At evaluation time it sees no choices, pair information, answer key or feedback. The [grader](serna/group_grading.py) separately checks unrestricted next-token hits, preference for the correct token over its opposite and whether both predictions in each pair were correct. A fixed preference gets exactly half of these balanced choices and no complete pairs.

The first panel uses the 48 previous held-out questions. We also [reserved 48 fresh questions](serna/pathway_audit.py) until every training run finished. Inside each fresh pair only the order of two words changes. Both prefixes have identical token counts for every token. Each panel contains 24 plumbing questions and 24 in other subjects. The subjects were held out of this practice schedule. Exposure during earlier language training is unknown.

## Reading conditions

- **Cold** starts a fresh prefix without carrying any lesson edits. Learned persistent connections are still present.
- **Source** rereads the ten source texts without gradients. In every new prefix session the only carried lesson input is the resulting 576-value slow weight matrix. This is the primary transfer condition.
- **Studied** adds the relevant target lesson without gradients, starting each subject from a separate copy of the source state. This condition is only run on the original panel.

## Reproduce

From the repository directory in WSL, use an unused output directory. If necessary, recreate the capped reference first with the [original study command](SERENA_GROUP_WRITER.md).

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m serna.uncapped_study \
  --base "$store/serena-meta-base-20261212" \
  --reference "$store/serena-group-study-20261213" \
  --output "$store/serena-uncapped-reproduction"
```

This run's local directory is `D:\Skynet-Training\serena-uncapped-20261213`. It holds summaries in `comparison.json`, fresh audit rows at the top level, and training histories, writer overlays, observation counts, source weights and scores in `token/` and `paired/`. The [read-only audit](serna/uncapped_grading.py) replays the capped reference source lessons and uses the exact saved source weights from the new runs.

To reopen a trained experimental writer on its clean parent, use the matching versioned overlay. The original full model remains on disk. Change `paired` to `token` for the ceiling-only experiment or `connected` to `base` for its control.

```python
from pathlib import Path
from serna.base import load_base
from serna.group_study import restore

store = Path("/mnt/d/Skynet-Training")
model = load_base(store / "serena-meta-base-20261212")
restore(model, store / "serena-uncapped-20261213" / "paired", "connected")
print(model.status())
```
