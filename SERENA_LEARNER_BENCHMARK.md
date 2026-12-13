# Does improving Serena's writer help her learn the next task?

**Pilot result.** Both writers made slightly better predictions early in unfamiliar tasks. The larger writer gained 0.145 percentage points over its starting value. A control that kept the original writer collecting examples did equally well. This run gives little evidence of a benefit from deploying the improved writer to shape its next round of practice.

## Three-generation pilot

The table reports the mean accuracy on the three affected sensors after 1, 2, 4 and 8 examples on 72 unfamiliar worlds. Decimals expose very small differences. There were only three independent training runs, all derived from the same trained parent. No checkpoint was selected on these scores.

| Writer | Initial | Generation 1 | Generation 2 | Generation 3 | Static collector at 3 | Shuffled feedback at 3 |
|---|---:|---:|---:|---:|---:|---:|
| Original size, 9,009 parameters | 54.691% | 54.731% | 54.760% | 54.782% | 54.753% | 54.727% |
| Expanded, 8,612,675 parameters | 54.691% | 54.807% | 54.814% | 54.836% | 54.850% | 54.695% |

The retained frozen baseline stayed at 54.691%. All initial and repeated fixed forecasts matched exactly across sizes. The capped active parent scored 54.655% on the same isolated test. The deployment check with the library and fitter present moved from 54.358% to 54.478% at the original size and to 54.579% with the expansion.

| Final minus comparison, in percentage points | Run 1 | Run 2 | Run 3 | Mean |
|---|---:|---:|---:|---:|
| Expanded loop minus fixed | +0.087 | +0.152 | +0.195 | +0.145 |
| Expanded loop minus shuffled | +0.141 | +0.152 | +0.130 | +0.141 |
| Expanded loop minus static collector | +0.011 | −0.109 | +0.054 | −0.014 |
| Expanded loop minus original-size loop | +0.076 | +0.054 | +0.033 | +0.054 |
| Expanded loop minus its first generation | +0.076 | −0.076 | +0.087 | +0.029 |

The expanded loop and its static-collector control had identical writer files after the first generation for all seeds. In generations two and three they chose different sets of examples in 54/72 and 53/72 practice worlds respectively. The changed collection decisions did not yield a consistent benefit. At the original size the loop beat its static control by 0.029 points. The run is too small to establish that either difference is reliably useful.

### Learning speed, retention and cost

| Unfamiliar rules | Starting writer | Original size, generation 3 | Expanded, generation 3 |
|---|---:|---:|---:|
| After 1 example | 51.03% | 51.03% | 51.01% |
| After 2 examples | 51.84% | 51.84% | 52.10% |
| After 4 examples | 55.45% | 55.57% | 55.57% |
| After 8 examples | 60.45% | 60.69% | 60.66% |
| After 16 examples | 68.68% | 68.16% | 68.35% |
| All 12 outputs correct after 16 | 31.81% | 30.73% | 31.16% |
| Worlds reaching 75% within budget | 16/72 | 12/72 | 14/72 |
| Restricted average examples to 75% | 16.56 | 16.61 | 16.58 |
| Recalled weights alone | 67.84% | 67.58% | 67.69% |
| Recalled weights after eight unrelated observations | 58.90% | 59.43% | 59.49% |

Early accuracy on fresh instances of familiar rules rose from 61.23% to 61.35% and 61.44% respectively. Early results on held-out rules also need the simple baselines for context. Exact lookup and majority each scored 50.00%, online gradient descent 56.01%, ridge 56.03%, nearest neighbor 56.29%, two-input tables 56.71% and three-input tables 57.03%. Three-input tables reached 84.48% at 16 examples.

An average loop generation took 3.54 seconds at the original size and 3.80 seconds with the expansion on the local RTX 3060, excluding initialization, exam and model loading. The full 24 training branches took 271 seconds and the native exam took 156 seconds. The 8,603,666 new parameters participated in the native writer's update path. CUDA warned about a cumulative sum without a deterministic implementation. Equivalent fixed forecasts and generation-one collector checks agreed in this run.

## The question

A writer can remember a particular rule, learn a better general update strategy, or improve because its own earlier development changes the experiences that train its next version. These are separate claims. This benchmark measures the second and tests a specific way the third could happen.

**Primary measure.** After one, two, four and eight examples of a new rule, how often does Serena predict the correct change to a working sensor? Average those four accuracies equally, first within a world, then across worlds and independent runs. The final generation is specified in advance. A lower training loss, an isolated best checkpoint or a better score on practice rules cannot establish success.

## What happens in one generation

1. The [deployed writer](serna/learner_generations.py) experiences a fresh set of worlds. Serena's existing inquiry policy scores 16 possible sensor settings without seeing their outcomes. It picks two unseen settings at a time for four rounds. A fixed observation budget disables stopping. Her native regional core, advisory neural verifier and writer process those eight outcomes without backpropagation.
2. During a restricted sleep step the writer replays its observations. It receives delayed practice feedback on 32 different settings after two, four and eight observations and on a separate read of its consolidated weights. The loss weights all 12 output bits equally, using the four forecasts equally. Practice-only outcome labels enter the loss after predictions. Backpropagation updates only the writer through its own local update computations. Regional communication and verifier ratings remain detached. This is supervised training of an update policy using simulated outcomes.
3. A generation has three such optimizer steps. The collector is fixed throughout a generation. The next generation starts with a fresh AdamW optimizer at 0.0007, zero weight decay and gradient norm limit 1. The only evolving state between generations is the writer's parameters. The learner never edits its training code, its loss function or the optimizer used during sleep.
4. After *all* practice is sealed, the [exam](serna/learner_exam.py) loads only those named parameters into a fresh copy of the same original writer on the unchanged regional core. The common parent keeps its original calibration and profiles. No new profiles, exercise solutions, local matrices, old activations, transcripts, optimizer moments or replay histories cross this boundary. Each world starts empty. The question stream has fixed order and budgets for every learner. It provides no query outcomes, output indices, family tags or scoring feedback.

## Matched comparisons

| Condition | What changes after each generation |
|---|---|
| Loop | The trained writer both learns and helps choose the next experiences through its effect on the existing inquiry policy. |
| Static collector | The student receives ordinary continuing writer training. Only the original writer collects the examples for it. |
| Shuffled feedback | The evolving writer collects examples. The teacher permutes later outcomes within each practice world, preserving all output frequencies. Live observations stay correct. |
| Fixed writer | A private candidate receives the same training work, then is discarded. The original writer is tested again to check for drift. |

Within a size the four arms use the same parent, initial weights, task seeds, settings, observation counts and optimizer step budgets. Actual selections can differ. The first generation of the loop and static collector must match. The static control tests specifically whether **redeploying the writer for experience selection** adds value over training a writer on experiences collected by the starting model. It does not disable the student's ability to learn. The shuffled condition can also change later selections.

The [expanded native writer](serna/metaplastic.py) adds three 2,048-unit hidden layers and 18 bounded residual controls to the existing hybrid. It uses 84 features derived from local activity, history, the four overlapping functional groups and the existing plasticity signals. The last layer starts at zero, preserving initial predictions. It is shared by world, speech and predictor updates and supports full checkpoint save and reload. The sizes have equal observation and update budgets. They use different amounts of compute.

This pilot starts at the active metaplastic parent `9e8da6451d5c`, with the plasticity ceiling removed for both sizes. It keeps the active parent's regional architecture. The optional group-connection overlays from the relay study are absent. It also records a capped parent reference. The main measurements disable library retrieval and programmed fitting to isolate the writer. Both are restored in a separate check on the initial and final loop writers. This benchmark leaves the active generation and its sleep optimizer untouched.

## Exams and retention

The [world generator](serna/learner_worlds.py) partitions the 4,096 possible 12-bit input states into disjoint practice and exam pools. Inside each world it randomly assigns three sensor outputs, their operands and signs. The learner sees all 12 inputs and predicts all 12 changes. Each of the eight possible three-output patterns occurs four times among 32 shuffled test probes. The exam withholds every probe from that world's 16 visible observations. Three independent runs each use eight worlds of each family, or 72 new-rule worlds and 48 familiar-rule worlds in total. Every generation faces the same fixed panel within a run. Repeated readings of the same probes are paired measurements.

- Practice covers switches and two-input parity. New combinations of those rules check whether the writer retains familiar learning abilities.
- The three withheld rule families are majority vote, selecting between inputs, and a gate that alternates between a single input and parity. These are new to this practice curriculum. Prior exposure during Serena's earlier development cannot be excluded. All families share one simulated sensory interface.
- [Scoring](serna/learner_metrics.py) also reports whole-state accuracy, including false positives on inactive outputs, and how many examples it takes to reach and maintain 75% active accuracy through the final checkpoint at 16. Worlds missing the threshold count as 17 for a restricted average. This convention is a summary of failures within the budget.
- Two separate checks read only the consolidated weights after a session reset, then again after eight unrelated observations reuse the same synapses. Both bypass the native prior using `core=False` because the ordinary first forecast ignores recalled weights. The unrelated task alternates between switch and parity across rows. Neither diagnostic contributes to the primary score.
- [Reference learners](serna/learner_baselines.py) see identical exam histories. They include local online gradient descent, ridge regression, exact lookup, nearest neighbor, per-output majority and exhaustive tables over up to two or three inputs. They have no preceding practice curriculum. Their scores put the task in context and do not match Serena's compute.

## Interpreting a run

Look for sustained gains over generation zero on unfamiliar rules, especially in later generations. Compare with both shuffled feedback and a static collector. Inspect the per-family and per-seed results, familiar abilities, whole predictions, retention and cost before treating a gain as worthwhile. The benchmark does not reject a candidate for a single temporary regression. A small seed count gives descriptive uncertainty only. Any promising effect needs independent training histories, more generations and fresh domains before making a broad claim about recursive improvement.

## Reproduction and reuse

In WSL from the repository, use an unused directory. The benchmark saves a plan, writer-only checkpoints, selected observations, training histories, sealed forecasts and [paired results](serna/learner_report.py). No model is activated automatically.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m serna.learner_generations \
  --base "$store/serena-meta-base-20261212" \
  --output "$store/learner-reproduction" \
  --width 2048 --generations 3 --steps 3 --seeds 3 --practice-n 4 --exam-n 8
```

The pilot is stored under `D:\Skynet-Training\serena-learner-benchmark-20261213`. To load the expanded initial writer on the actual core, use a disposable parent as below. Use generation 1, 2 or 3 with mode `loop` to study a learned successor. The existing full-model save method can store a separate generation.

```python
from pathlib import Path
from serna.base import load_base
from serna.learner_exam import attach, check_plan

store = Path("/mnt/d/Skynet-Training")
study = store / "serena-learner-benchmark-20261213"
cfg, parent = check_plan(study)
model = load_base(store / "serena-meta-base-20261212")
assert model.identity == parent
writer = attach(model, study, cfg, 0, cfg.width, "fixed", 0)
print(model.status()["writer_parameters"])
```

For a new native expansion on a clean parent without any study files, use `model.expand_writer(width=2048, seed=731)`. The rate ceiling is a separate choice. To run the benchmark with the original ceiling enabled in both arms, pass `--capped`.
