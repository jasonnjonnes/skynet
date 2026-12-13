# Training the writer from individual neuron groups

The [follow-up study](SERENA_UNCAPPED.md) resets both writers, removes the final plasticity limit and tests a separate paired training objective. It also checks the original and revised writers on a fresh set of 48 questions.

## Design

The [earlier connection test](SERENA_PATHWAYS.md) gave the regional core a temporary pathway matrix. In the simulated world learner, regional activity reached the rest of the learner through a summary of 24 means and eight context values. These summaries still serve the existing verifier and world learner.

The experimental [group controller](serna/metaplastic.py) gives the hybrid writer an additional direct input. It receives the first firing level, second firing level and incoming message for each of the six regions' eight groups. All 48 groups remain individually addressable. The measurements average across depth. They do not retain the identity of each layer or each neuron. During a sensor lesson the input and outcome of a single observation are combined. On text, the writer gets the three channels separately for each token.

The controller connects those signals to the original writer's four overlapping learned groups and 18 existing adaptation controls. A speech update keeps its regional rows separate. In world learning each group can contribute to every output's controls. Activity still passes through the existing local plasticity equations, eligibility traces, protection, consolidation and advisory verifier. No rule identifies the problem type or chooses an analogy. This particular connection layout is an engineering experiment.

| Learned component | Parameters |
|---|---:|
| Shared metaplastic writer in both versions | 9,009 |
| Additional directed links between regions, shared across layers | 1,920 |
| Direct inputs from neuron groups to writer controls | 10,368 |
| Total connected writer | 21,297 |

The new parameters start at zero. For each session the trained connections initialize a fresh matrix, and the existing live feedback can modify its local copy. The new persistent weights learn from later errors during sleep or explicit training. In ordinary [speech sleep](serna/base_speech_sleep.py), autograd follows the replayed writer's decisions and the last regional block's connections. The [matched study](serna/group_study.py) also differentiates through all 16 frozen regional blocks on the later questions. The recorded lesson activity and verifier ratings are detached. This is a delayed supervised training signal. Ordinary online reads use no backpropagation.

## Matched GPU study

Both arms started at the same verified neural hybrid, `9e8da6451d5c`. We read the same ten [practice lessons](serna/pathway_lessons.py) and used the same 60 practice questions in the same seeded order for three passes. Each update replayed a lesson and reset fast state before scoring its six later completions. Only the ten practice subjects contributed to gradients. Each arm received 30 AdamW updates with learning rate 0.0025, no weight decay, 1,515 prose token observations and 180 graded practice completions counting repeats. The target was the next token over the full 1,024-token vocabulary. The optimizer updated the native writer, including the link strengths and group inputs in the connected arm. Core language weights and verifier parameters stayed fixed. There was no separate classifier.

The two exports were saved before evaluation. Three validation subjects were reserved. Eight different exam subjects provided 48 unseen prefixes, including 24 about plumbing. “Unseen” means withheld from this experiment. We cannot exclude prior exposure to these subjects during Serena's earlier language training.

| Training measurement | Base | Connected |
|---|---:|---:|
| Mean practice loss, first pass | 6.01897 | 6.00919 |
| Mean practice loss, third pass | 6.01904 | 5.95509 |
| Parameters changed | 8,748 | 19,308 |
| Elapsed training time | 83.4 s | 92.4 s |
| Peak GPU allocation | 5.95 GiB | 6.62 GiB |

All 1,920 learned edges and 8,640 of the 10,368 writer input weights changed. Each of the 48 neuron groups changed 180 weights, including contributions from all three channels. The median gradient norm before clipping was 0.0939 for the edges and 0.0000113 for the direct writer inputs. These are different parameter groups with different scales and downstream effects. The gradients show that both receive credit. The evaluation below tests what that credit accomplished.

## Evaluation

[The grader](serna/group_grading.py) supplies a prefix to the model in a fresh session. It records the unrestricted next-token forecast and then compares the correct word's score with the opposite word's score. Neither candidate is given as an option in the input. The paired prefixes differ in ways that reverse the correct answer. A system that always favors “on” or “up” can score 50% on individual choices but will never solve both sides of a pair.

All conditions reread the same source prose through the writer and verifier in a fixed order. Only the consolidated speech matrices carry into fresh question predictions. Each question starts clean with the same slow edits and the trained weights. The study then locks all first-attempt scores, gives each new subject its own short explanation, resets, and rechecks that subject's questions without answer feedback. The subject-specific edit never reaches another subject. A cold check removes the slow edits entirely. No prompt includes an earlier lesson or a transcript.

### Results on previously unseen subjects

| Scoring method | Base after training | Connected after training |
|---|---:|---:|
| Preferred the right word on source practice questions | 30/60 | 30/60 |
| Preferred the right word on validation | 8/18 | 8/18 |
| Preferred the right word on new subjects | 25/48 | 25/48 |
| Both directions of a new question pair | 1/24 | 1/24 |
| Preferred the right word on plumbing | 12/24 | 12/24 |
| Both directions on plumbing | 0/12 | 0/12 |
| Preferred the right word after reading the new subject | 25/48 | 25/48 |
| Plumbing after reading the plumbing lessons | 12/24 | 12/24 |
| Correct unrestricted next token on new subjects | 0/48 | 0/48 |

The original Serena before these 30 updates made the same 48 two-way choices. Adding the connections changed none of those choices. In one plumbing pair only a single pipe was available, and the question changed whether it was clear or blocked. Reversing that fact did not produce two correct answers. These results provide no evidence of better concept learning or transfer. Even successful answers on this self-contained text test could come from existing knowledge. Establishing transfer would require a reliable advantage over matched controls.

### What the lower loss means

| Condition | Mean held-out next-token loss, lower is better | Mean after short target lesson |
|---|---:|---:|
| Before additional training | 6.04450 | 6.04351 |
| Trained base | 6.04598 | 6.04580 |
| Trained connections and writer input | 5.97788 | 5.97807 |
| Trained connections with direct group input to the writer zeroed | 5.97820 | 5.97849 |
| Trained group input with the learned link strengths zeroed | 6.04627 | 6.04548 |

Each intervention uses the same trained connected writer and independently removes one contribution during reading and prediction. This measures dependence at evaluation. It cannot identify how learning would have proceeded if that contribution had been absent throughout training.

The mean probability of the correct word rose from 0.497% to 0.540%. The opposite word rose from 0.494% to 0.538%. Each gained probability on 47 of 48 items. This is consistent with making the four frequently used completion words more likely. The result gives little reason to believe the system learned to discriminate the causal changes. Keeping the learned links while disabling the group inputs retained nearly the entire loss improvement. The loss benefit almost disappeared when the learned links were zeroed. A more informative future objective would reward changing the prediction appropriately when the evidence changes. Such an experiment should reserve fresh subjects and keep the consequence of every intervention hidden until after the prediction.

The study uses one seed and hand-written examples. GPU training requested deterministic algorithms where supported. PyTorch warned that CUDA cumulative sums and the memory-efficient attention backward operation may be nondeterministic. Small loss differences need replication.

## A separate limit in the writer

Reloading the trained connected writer over the full base reproduced all 48 cold two-way preferences and all 48 unrestricted top tokens. This checks reproducibility, not accuracy. We then replayed the ten source lessons with the saved weights and measured the local plasticity multiplier before the existing upper bound. For each of 505 observed tokens there were six regions and eight writer outputs per region. **All 24,240 values exceeded the cap of 1.0.** They ranged from 1.038 to 2.209 with a mean of 1.160. The log is `reopen.json`.

In [the writer](serna/metaplastic.py), the rate and sensitivity controls feed this multiplier. Above the ceiling, varying them slightly has no effect on the capped output and the gradient there is zero. Both controls' new input weights stayed at initialization. A third output, predicted gain, informed the verifier but the study replay treated verifier ratings as fixed. That output also received no direct training gradient. Other controls, including protection, still modulated actual edits. The cap does not imply all synapses changed at a maximum rate. This measurement describes the saved model on the replayed lessons. It does not prove what happened at every training step or establish the cause of poor accuracy. The comparison preserves the existing hybrid equations in both arms.

## Reproduce and reopen

The experiments ran on the local RTX 3060. Results are in `D:\Skynet-Training\serena-group-study-20261213`. The two safetensors files contain the trained writers, each paired with a JSON record of its parent identity, checksum, training history and gradient norms. The five score reports contain individual margins, free predictions and losses. The comparison report derives both word probabilities from these measurements. The exam and practice data are separate. No test case was installed in the active base.

To repeat in a new folder, from the project directory in WSL run

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m serna.group_study \
  --base "$store/serena-meta-base-20261212" \
  --output "$store/serena-group-study-reproduction" --epochs 3
```

To work on a disposable model with one trained writer, start from the clean parent. Set the last argument to `"base"` to study the matched control.

```python
from pathlib import Path
from serna.base import load_base
from serna.group_study import restore

store = Path("/mnt/d/Skynet-Training")
model = load_base(store / "serena-meta-base-20261212")
restore(model, store / "serena-group-study-20261213", "connected")
print(model.status())
```

For an experiment from the original writer with zero-initialized group connections, use `model.enable_group_writer()` directly on the clean parent. A normal `model.save(new_directory)` saves an independent full generation with these connections enabled. The study exports capture learned weights and buffers. They do not resume the temporary study optimizer.
