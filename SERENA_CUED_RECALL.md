# Can one detail bring back an earlier experience?

Seeing a Super Nintendo on a shelf could bring back the game you played on it, the room you were in and who was there. The console is the cue. The interesting part is the return of information missing from the shelf. Recognition of the object and recovery of the specific episode can succeed or fail separately.

## Evidence from people

| Finding | What it suggests for Serena |
|---|---|
| In [Berntsen, Staugaard and Sørensen's sound and scene experiments](https://doi.org/10.1037/a0029128), unique sounds triggered more memories than sounds shared by multiple scenes. [Berntsen's review](https://pmc.ncbi.nlm.nih.gov/articles/PMC7741080/) discusses spontaneous memories in everyday life. | Give the system a chance to retrieve from an ordinary sensory input alone. Measure how diagnostic a cue is among competing experiences. |
| [Ison and colleagues](https://pubmed.ncbi.nlm.nih.gov/26139375/) recorded human medial temporal neurons during learning. Some neurons that responded to one picture also began responding to a newly associated picture within a few exposures. | Bind features active during the same experience. Repeated exposure can reinforce an association. These recordings measure firing, not the strength of an individual synapse. |
| In [Horner and colleagues' event memory study](https://pubmed.ncbi.nlm.nih.gov/26136141/), retrieval reinstated representations of event elements that people were not asked to recall. This is evidence for hippocampal pattern completion. | A partial cue should help recover missing information. Select the recalled pattern before revealing any questions. |
| [Human CA3 tissue measurements and modeling](https://pubmed.ncbi.nlm.nih.gov/39667938/) found sparse connectivity and reliable transmission. [Human recordings during free recall](https://pmc.ncbi.nlm.nih.gov/articles/PMC2650423/) found reactivation of episode-responsive cells before a spoken report. | Synapses are connections between neurons. An input can reactivate an existing network. The studies do not provide a single numerical measure of how strongly a person remembers an event. |
| [Kuhl and colleagues](https://pubmed.ncbi.nlm.nih.gov/21436044/) found less distinct neural reactivation when memories competed. [Research separating successful recall, precision and vividness](https://pubmed.ncbi.nlm.nih.gov/27776631/) also cautions against a single memory-strength score. | A familiar cue may activate the wrong association. Test a familiar distractor and score accuracy separately from the strength of activation. |

## Small experiment

**There was a modest partial-cue benefit.** Three runs each visited 18 synthetic worlds in six parallel streams. At the end we tested the first 15 worlds, for 270 earlier tasks. All conditions used the same endpoints and the same 32 private questions per task. The focal prediction was binary and balanced, with 50% chance accuracy. In the original visits, after 16 observations, accuracy averaged 60.88%.

| Sensory reminder at the end | Correct on old rule | Agreed with original decisions | Mean read strength |
|---|---:|---:|---:|
| None | 50.24% | 52.53% | 0.00 |
| One earlier input, 6 of 12 features visible | 50.23% | 52.62% | 0.18 |
| One earlier input, 10 of 12 visible, primary test | 51.24% | 54.87% | 0.77 |
| Equally familiar cue from another world, 10 visible | 50.16% | 53.82% | 0.77 |
| Previously unseen full input, 10 visible | 50.36% | 52.81% | 0.23 |
| Four earlier inputs, 10 visible in each | 51.35% | 55.31% | 0.80 |
| One earlier input, all 12 visible | 52.95% | 57.40% | 1.00 |
| Four earlier inputs, all 12 visible | 53.29% | 57.80% | 1.00 |

The primary cue improved accuracy by 1.15, 1.46 and 0.38 percentage points across runs. On the subset of analogous systems, the change was 49.76% to 51.77%. On first-encounter four-input rules it was 50.76% to 50.56%. The three runs are independent replicates. Lanes within each run share a writer. This is preliminary evidence of weak access to a learned response, with substantial room for improvement. Reproducing old decisions can reproduce mistakes.

**A familiar cue can pull in the wrong direction.** The mismatched cue had the same average activation as the intended partial cue and changed 9.29% of focal decisions relative to no cue. It yielded no accuracy benefit. Activation measures how closely the cue echoes a stored pattern. It is uncalibrated and cannot tell us whether the recalled content is reliable.

An exploratory check found 217 partial cues matching just one public input in the stream and 53 matching multiple inputs. Their gains were 0.82 and 1.71 points, respectively. This small split did not reproduce a distinctiveness advantage. It counts matching sensor inputs, which can occur within the same episode. Of the unseen inputs, 51 of 270 had at least one familiar match after two features were hidden. All cases stayed in the results.

## What was implemented

The opt-in [sensory association module](serna/sensory_links.py) adapts Serena's existing [delta write](serna/association_trial.py) and [familiarity readout](serna/span_memory.py). It uses an engineering approximation inspired by the studies above. The numerical update, projection size and activation thresholds are design choices.

1. During ordinary learning, the [context estimator](serna/context_memory.py) infers which earlier observations belong with the present experience. After local writes and verifier feedback, the system binds these sensory patterns to the current fast weights and concept contribution, before library retrieval.
2. Each signed input and its pair features activate a sparse distributed code through a fixed random projection. A lane-local matrix learns to reconstruct both the code and the connected weight pattern. Each coactivation corrects half of the remaining projection error. A conflicting association can also change that projection. The matrix stores no world IDs, answer lists or per-episode slots.
3. A sensory event with no observed outcome triggers a read through [WorldLearner.observe](serna/world_learner.py). Missing features are zeros. The reconstructed code determines how much the recovered weights influence the normal readout. Multiple cues are pooled by familiarity. A subsequent real observation retires that temporary read. The model still has its normal experience history, but the association read itself accesses only its projection, matrix and the current cue.
4. The [pilot](serna/cue_pilot.py) gives the learner neither outcomes nor task names with the reminders. Each cue comes from a randomly chosen old input. The wrong-cue condition rotates the same cues across tasks. No test questions reach the association read. The [grader](serna/cue_report.py) selects the focal outputs after forecasts are sealed.

The experiment used the frozen regional backbone and verifier, the 8.61M-parameter trainable writer and the existing context inference path. The association used 6,135,808 dynamic values per stream, about 23.4 MiB in float32. Its reads required no backpropagation. The training trajectories still used the writer's ordinary delayed gradients. Initial and final writer hashes matched the earlier inferred-context pilot in all three runs. All original end-of-lesson binary predictions matched as well.

This test uses masked versions of familiar synthetic inputs. It does not test visual recognition, a different picture of the same object, autobiographical experience or autonomous thought. The matrix is session-local. The test leaves the active checkpoint untouched. Training and testing took 62 seconds total for three runs with six parallel streams each, excluding loading and grading.

## Reproduce

Use a fresh output directory in WSL from the repository.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
out="$store/serena-cue-repeat"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m serna.cue_pilot --base "$store/serena-meta-base-20261212" --output "$out"
python -m serna.cue_report "$out"
python -m unittest tests.test_sensory_links
```

The original results are in `D:\Skynet-Training\serena-cue-recall-20261213`. The post-hoc overlap split is in `cue-overlap.json`. The current grader includes it under `exploratory` in new reports. CUDA warned that cumulative sums can vary slightly between executions.
