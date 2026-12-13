# Does Serena learn faster as she travels through related worlds?

## Whole-core follow-up on December 13

**Learning slowed in all six repeats on related tasks.** The average improvement over arrival in the first few examples fell by 3.97 percentage points (descriptive paired 95% bootstrap interval −5.47 to −2.76). On first encounters with new four-input rules, the change in early gain was −0.17 points (−0.80 to +0.39). There was no clear acceleration on those tasks either. Chance is 50%.

| Unlocked model | First two rounds | Last two rounds | All six rounds |
|---|---:|---:|---:|
| Related task, on arrival | 51.65% | 51.35% | 51.50% |
| Mean accuracy after 1, 2, 4 and 8 examples | 56.12% | 51.84% | 53.33% |
| Early gain over arrival | +4.47 points | +0.50 points | +1.83 points |
| Related task after 16 examples | 65.63% | 53.67% | 58.01% |
| Related tasks sustaining at least 75% | 40/144 | 2/144 | 43/432 |
| Identical decision on all 32 probes after 16 examples | 4/144 | 49/144 | 92/432 |
| First-time four-input rule after 16 examples | 52.50% | 51.84% | 52.17% |

Each round contains a source system, an analogous application and a first-time rule. The results use the balanced focal output on private inputs. Each two-round window contains 12 lanes per round in six independent repeats, giving 144 tasks per category. Gains use unrounded values.

The near-identical arrival scores conceal a substantial change in what Serena did with the next 16 examples. Even among tasks where she varied her answers, final accuracy went from 66.07% to 55.56%. The additional constant answers therefore explain only part of the decline. Of the 49 constant cases late in the sequence, 26 always predicted no change and 23 always predicted a change. The training objective includes nine static outputs per world, but a bias toward no change alone cannot explain both patterns.

When each of the three application pairs returned with new wiring, all three showed smaller gains. Early improvement averaged 3.25 points on their first appearance and 0.41 on their second. Final accuracy fell from 62.59% to 53.43% on this comparison of the first three and last three rounds.

For context, the earlier related sequence ended at 52.80% after 16 examples in the final two rounds, with 59 constant decisions. The unlocked model ended at 53.67%, with 49 constant decisions. There was no new control run. The historical difference cannot isolate the effect of core training because verifier and interface training also changed. These data show the slowdown persists with the core open. They do not establish its cause.

### Experimental design

The [unlocked runner](serna/continuous_unlocked.py) uses just the related sequence, with the same six seeds, initial weights, 12 lanes, applications, budgets and hidden probes as below. Each replica visits 18 worlds without a transplant, reset or rollback. Every parameter of the regional core and the world learner is eligible to change. The two modules share the writer and part of the verifier. Those tensors get a single update. Fixed sensor calibration, the simulator, stored library entries and the grader stay outside the optimizer.

### Were the core changes real?

The preselected checkpoint for replica 0 contained **1,410,742,890 changed values out of 2,751,380,809 core parameters** (51.27%). This compares its stored values directly with the starting checkpoint after 18 worlds. It excludes the separately counted writer and verifier. All 768 groups across 16 blocks and six regions changed. The token embedding, separate action policy and monitoring heads, and the reasoning loop's binary continuation head received no persistent change. This is a test on simulated sensors, so the language region firing here says nothing about conversational ability.

| Region | Weights differing from the original checkpoint |
|---|---:|
| Language | 215,005,446 |
| Memory | 209,254,223 |
| Reasoning | 215,685,941 |
| Prediction | 212,995,841 |
| Subconscious | 210,369,802 |
| Monitor | 214,682,346 |
| Outside the six group banks | 132,749,291 |

The full comparison is in `endpoint-diff.json`. All six repeats recorded edits in 768 of 768 groups and changes to the writer, world learner, verifier and core in every one of 18 steps. Initial writer checksums match the corresponding earlier related runs. The original checkpoint and the separate endpoint both passed file checksum verification. The [small-model tests](tests/test_continuous_unlocked.py) compare the deferred bank gradients with ordinary backpropagation, verify preservation across worlds, reopen a saved endpoint and check that changing probe inputs leaves the learned weights identical.

### What changed during learning

- Each observed batch makes the usual local writes. The next visible batch scores the previous predictions on all 12 outputs. The same later observations supply the verifier with confidence and edit feedback. The four prediction losses and four verifier losses are averaged separately and added. Probe answers never train either model.
- The benchmark takes one persistent optimizer step after the final measurement in each world. The next world's arrival score therefore includes that step. This is joint training with backpropagation. These scores cannot isolate autonomous improvements by the subconscious.
- A differentiable pass recomputes the sensor and reflection features of practice settings. Regional feedback also carries gradients through the recurrent processing of the current lesson. Every persistent step refreshes the full sensor cache. Gradients stop at world boundaries while values, memories and optimizer statistics continue.
- AdamW uses 0.0007 for the writer, verifier and smaller world modules and 0.00002 for the rest of the core outside the large regional banks. Each group has norm clipping at 1 and no weight decay. The [large banks](serna/continuous_banks.py) use a factored second moment, unit RMS clipping and a relative step of 0.002. The implementation retains activation and derivative pairs until all uses finish, then computes one block's weight gradients at a time. This keeps the 12 GB GPU from having to hold a second complete set of bank matrices and two full Adam moments.
- The benchmark records per-step counts of changed stored values after rounding. Adding those counts across steps would double-count repeat edits. Some weights can receive no gradient on this task, including token embeddings, speech-only heads and modules that select which observation to request. Here the curriculum supplies the observation sequence.

### Reproduction

Run in WSL from the repository with a fresh output directory.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
out="$store/continuous-unlocked-repeat"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m serna.continuous_unlocked --base "$store/serena-meta-base-20261212" --output "$out" --one-replica
for i in 2 3 4 5 6
do
    python -m serna.continuous_unlocked --base "$store/serena-meta-base-20261212" --output "$out" --one-replica --resume || exit 1
done
python -m serna.continuous_report "$out"
```

The first two independent repeats ran in one process. GPU memory pressure on Windows slowed the second repeat. After it completed, the remaining repeats used separate processes, expandable GPU memory segments and explicit releases of unused cache between stages. The runner validates saved predictions and the unchanged experiment plan before skipping a completed repeat. No partial world or partially learned stream is resumed by this command.

The local directory is `D:\Skynet-Training\serena-continuous-unlocked-20261213`. All six runs produce forecasts and change logs. For storage efficiency the plan selects replica 0 in advance for the full ending model in `endpoint` and the live stream and optimizer state in `0-unlocked-stream.safetensors`. These are separate from the active generation. The ordinary sleep counter tracks the inherited sleep history. Count the 18 additional joint updates using the experiment log. CUDA warned that cumulative sums and attention backward can vary slightly between executions.

## Earlier writer-only optimization on December 13

**A related lesson helped early in the sequence. Learning slowed as the sequence continued.** On the first two blocks, studying a related system gave Serena a 7.71 percentage point advantage after 16 examples over studying a different rule. On the last two blocks the advantage was 0.24 points. Chance is 50% on the balanced, binary focal prediction.

| Related sequence | First two blocks | Last two blocks |
|---|---:|---:|
| Analogous task on arrival | 51.87% | 50.95% |
| Early accuracy on the analogous task | 56.15% | 51.64% |
| Early gain over arrival | +4.29 points | +0.68 points |
| Analogous task after 16 examples | 65.67% | 52.80% |
| Analogous tasks reaching and sustaining 75% | 40/144 | 0/144 |
| New four-input rule, early gain over arrival | +0.57 points | −0.01 points |
| New four-input rule after 16 examples | 52.67% | 51.56% |

Early accuracy averages scores after 1, 2, 4 and 8 examples. The change in early gain on analogous tasks was −3.60 points (paired 95% bootstrap interval −5.06 to −2.59). Even when comparing each application pair's first and second encounter with fresh wiring, all three declined. Average early accuracy fell from 55.08% to 51.35% across those encounters. The first-time four-input tasks stayed close to chance.

| Analogous tasks across all six blocks | On arrival | Early accuracy | Early gain | After 16 examples | Sustained 75% |
|---|---:|---:|---:|---:|---:|
| Related | 51.44% | 53.22% | +1.78 points | 57.73% | 41/432 |
| Different rule | 50.91% | 51.80% | +0.89 points | 54.94% | 18/432 |
| Fixed writer, related | 51.46% | 53.18% | +1.72 points | 57.68% | 42/432 |

The related history improved early gain over the different-rule control by 0.89 points (95% interval +0.12 to +1.56). Training the writer added only 0.06 points compared with the fixed writer (−0.04 to +0.13). Differences use unrounded values. The fixed writer also fell from 65.69% to 52.69% after 16 examples. These runs provide no evidence of steadily increasing learning speed or a clear benefit from optimizing the writer over 18 steps.

### Where the slowdown shows up

After 16 examples, Serena gave the same binary decision on all 32 varied test inputs in **3 of 144** early analogous tasks and **59 of 144** late ones. In those 59 cases, she always predicted no change 29 times and always predicted a change 30 times. The fixed writer went from 3 to 57 constant decisions. This additional diagnostic measures the focal output only. A constant decision earns exactly 50% here.

One possible source of interference is the fitter pooling past observations even as sensor roles change. The runs do not identify the cause. A follow-up could keep the entire stream and all learned weights intact, varying only which past observations influence the current fit. Compare the constant-decision rate and early gain on the same tasks.

## What continued

The [runner](serna/continuous_run.py) starts one expanded, uncapped 8,612,675-parameter writer on the same regional Serena parent in each independent run. Nothing is transplanted between worlds. It creates one stream and one AdamW optimizer per learning run. The same writer, optimizer moments, fast and slow weights, protection, activity history, neural verifier state, recurrent regional state, concept estimates, strategy, eligibility traces and raw experience history continue through all 18 worlds. Only the gradient graph ends at the boundary. Tensor values are retained. Each run ends with 90 processing events, 288 actual observations per lane and 18 optimizer steps in the learning arms.

The existing regional backbone and verifier parameters are held fixed. Their live states evolve. Native local updates run throughout. For each world the writer learns from forecasting the next visible observations after 1, 2, 4 and 8 readings. The four losses count equally over all 12 outputs. A single writer-only update follows the 16th reading, with AdamW at 0.0007, zero weight decay and gradient norm limit 1. This uses backpropagation through the current world's updates. No special reset, task identifier, expert selection, new cross-domain matching algorithm, answer-driven rollback or hand-picked memory is introduced.

The normal skill library and within-task fitting routine are available throughout. In this design the fitter has access to the entire accumulated history. Dynamic retrieval uses the most recent 16 observations. A positive result could reflect any of these mechanisms in combination. This experiment measures continuous system behavior. The earlier [writer-only experiment](SERENA_LEARNER_BENCHMARK.md) tested a different question.

## Curriculum and controls

Each of six independently trained replicas processes 12 parallel streams. Each stream has its own state. The streams share a writer and its updates within a replica. Each of three conditions starts with the same weights for that replica.

- **Related** studies a system, encounters another use of the same relationship, then faces a new rule. All learning stays on.
- **Different rule** sees the identical sensor settings but a different primary relationship in each source world. Its corresponding target and new-rule worlds have the same observations and correct answers as in the related condition.
- **Fixed writer** receives the related sequence and retains all experience, including local weight updates. Only the optimization of the writer's own parameters is off.

A [block](serna/continuous_worlds.py) contains three worlds. Every stream visits six blocks. The related pairs simulate electrical cutover and reservoir inlet selection, voting and temperature-sensor consensus, or direction control and a conveyor reversing clutch. The focal rule chooses an input, takes a majority or conditionally reverses a sign. When the application changes, one focal input moves to a former secondary sensor and the other two stay in place. The primary output is unchanged. Secondary relationships also change. The second encounter with each application pair uses fresh randomized wiring and sensor settings.

The third world in each block introduces a four-input rule for the first time in this run. The six rules are parity, qualified voting, conditional routing, majority-based reversal, exceptional override and switched parity. All six appear once in every position across the six replicas. The order also balances which rule immediately precedes another among the six challenges. These are synthetic systems on a shared 12-bit interface. The names describe the simulated relationships and are never shown to Serena. Results do not establish transfer between real textbooks or natural-language subjects.

## What counts as faster learning

Each world supplies 16 observations and 32 separate test settings. Test inputs occupy a disjoint half of the sensor space. No input repeats within a lane. The simulator balances all 16 combinations of four sensors once in practice and twice on the test. Target values are generated by the simulator. Only the grader uses the hidden answers and the identity of the focal output. Probe forecasts give no learning feedback.

The [grader](serna/continuous_metrics.py) evaluates the same 32 probes on arrival and after 1, 2, 4, 8 and 16 readings. Early accuracy averages the four budgets from 1 through 8. Subtracting arrival accuracy measures improvement during the new lesson. A separate measure starts after the first reading to check the effect of the initial native forecast. The time-to-75% measure requires 75% or higher on all remaining measured budgets. Missing the threshold within the lesson counts as 17 in the restricted mean.

The [paired analysis](serna/continuous_report.py) compares related with different-rule histories and the first two blocks with the final two. It contrasts that progression with a fixed writer that keeps its local memories. There are 432 related target instances and 432 first-encounter challenges per condition, but only six independent writer runs. Resampling operates on those six paired runs. Uncertainty estimates are descriptive. The CUDA runtime warned that its cumulative sum operation is not guaranteed deterministic.

## Reproduction

In WSL, from the repository, choose a fresh output directory.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
out="$store/continuous-repeat"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m serna.continuous_run --base "$store/serena-meta-base-20261212" --output "$out"
python -m serna.continuous_report "$out"
```

The local study is in `D:\Skynet-Training\serena-continuous-20261213`. Each run stores its forecasts separately from the complete final state. The [resume helper](serna/continuous_resume.py) reopens an entire stream for future work on its original parent. Its context restores the parent after use.

To reproduce the constant-decision counts using just the saved forecasts and the curriculum, run the following in the repository.

```python
from pathlib import Path
import torch
from safetensors.torch import load_file
from serna.continuous_worlds import curriculum

study = Path("/mnt/d/Skynet-Training/serena-continuous-20261213")
for arm in ("related", "fixed"):
    counts = []
    for i in range(6):
        scores = load_file(study / f"{i}-{arm}-scores.safetensors")["scores"]
        for j, world in enumerate(curriculum(i)):
            if world.stage == "analog":
                decisions = scores[j][torch.arange(12), -1, :, world.active[:, 0]] > 0
                counts.append(decisions.sum(-1))
    toggles = torch.stack(counts).reshape(6, 6, 12)
    for blocks in (toggles[:, :2], toggles[:, -2:]):
        print(arm, int((blocks == 0).sum()), int((blocks == 32).sum()))
```

To resume a complete stream, use its original parent.

```python
from pathlib import Path
from serna.base import load_base
from serna.continuous_resume import resume

root = Path("/mnt/d/Skynet-Training")
study = root / "serena-continuous-20261213"
base = load_base(root / "serena-meta-base-20261212")
with resume(base, study, index=0, arm="related") as (state, optimizer):
    print(state.events, state.experience.x.shape)
```
