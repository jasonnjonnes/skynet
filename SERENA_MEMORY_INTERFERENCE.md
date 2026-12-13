# Memory interference in continuous learning

## December 13 results

**Serena adapted better to the current system in every paired run. Access to older systems remained near chance.** On related tasks in the final two rounds, the inferred context improved early gain by 2.96 percentage points and accuracy after 16 examples by 18.49 points. The latter improvement ranged from 14.58 to 23.18 points across the six paired runs. Chance is 50%.

| Final two rounds, six pairs | Lifetime evidence | Inferred context |
|---|---:|---:|
| Related task at arrival | 50.17% | 53.08% |
| Mean accuracy after 1, 2, 4 and 8 examples | 51.43% | 57.30% |
| Early gain over arrival | +1.26 points | +4.22 points |
| Related task after 16 examples | 52.91% | 71.40% |
| Related tasks reaching and sustaining 75% | 0/72 | 35/72 |
| Same decision on all 32 private inputs | 27/72 | 0/72 |
| New four-input rule after 16 examples | 52.52% | 58.29% |
| Source task after 16 examples | 52.39% | 54.64% |

| Related task, final two rounds | First three pairs | Next three pairs |
|---|---:|---:|
| Early gain, lifetime | +1.39 points | +1.13 points |
| Early gain, inferred | +3.39 points | +5.06 points |
| After 16 examples, lifetime | 52.78% | 53.04% |
| After 16 examples, inferred | 71.61% | 71.18% |

The average gain within the inferred condition rose from 3.78 points in the first two rounds to 4.22 in the last two. Only two of six repeats improved on that comparison. The gain over the lifetime method replicated in all six. This supports reduced interference on the current lesson. It does not establish that the learning algorithm keeps improving itself.

### What changed in the evidence

On late related tasks, the average number of readings contributing to the final fit dropped from 248 to 33.82. The mean absolute association between the constant feature and the focal outcome fell from 0.634 to 0.017. That is consistent with less pressure to answer the same way regardless of input. The experiment changed multiple consumers of the same evidence together, so it cannot isolate which one contributed most.

The simulator gives related tasks the same set of changing outputs, while other systems often reassign them. Change rates therefore provide a useful clue here. The detector has no way to tell two input rules apart if their output statistics look alike. Results on this simulator do not establish general conceptual transfer. A useful harder test would keep output frequencies and active outputs fixed while switching the input relationships at unpredictable times.

### Returning to old systems

| Earlier related tasks, first five rounds | Lifetime evidence | Inferred context |
|---|---:|---:|
| After four examples during original visit | 52.86% | 57.71% |
| After 16 examples during original visit | 56.63% | 68.09% |
| At the end, without a reminder | 50.28% | 49.88% |
| At the end, after four familiar examples | 52.53% | 51.82% |

Selecting a span of recent evidence helps the current fit. It does not yet provide a way to reinstate a previously useful, nonconsecutive span. An older context would need to compete with the current one on the basis of fresh observations. Four reminders provided no clear recall advantage in this trial.

The pilot and replication took 128 seconds each for the six trajectories per panel, excluding model loading and grading. The active checkpoint is unchanged. Context inference remains opt-in.

## Background

The [previous experiments](SERENA_CONTINUOUS.md) showed less improvement from the same number of examples late in a sequence. A large fraction of the core changed during the unlocked experiment. That still left two other explanations worth checking. A long history can drown out evidence for a new rule, and the same sensor can have different meanings in different environments.

## What prompted the change

- In a human memory study, lower overlap between hippocampal representations of similar scenes predicted less interference in subsequent learning. [Favila, Chanales and Kuhl, 2016](https://pubmed.ncbi.nlm.nih.gov/27925613/)
- Human fMRI work on related events found evidence of both separation and integration in different hippocampal subfields. That suggests keeping durable shared information while distinguishing competing episodes. [Memory reactivation during learning, 2021](https://pubmed.ncbi.nlm.nih.gov/33239402/)
- In motor learning, the COIN model distinguishes updating a memory from changing which memories influence current behavior. This matters when interpreting a better prediction as evidence of new learning. [Heald, Lengyel and Wolpert, 2021](https://pubmed.ncbi.nlm.nih.gov/34819674/)
- Bayesian online change detection maintains probabilities for how long the current process has persisted. MOCA applies this idea to meta-learning without task labels. [Adams and MacKay, 2007](https://arxiv.org/abs/0710.3742) and [Harrison et al., NeurIPS 2020](https://arxiv.org/abs/1912.08866)

The human studies motivate separating interference from retrieval. The implemented statistical calculation comes from online change detection in machine learning. It is an experiment in the world learner, with no claim that neurons compute this formula.

## What Serena can see

The [new working memory](serna/context_memory.py) is optional through `net.empty(batch, infer_context=True)`. After each real observation it estimates a probability for each possible length of the current context, separately for each stream. It observes which outputs changed, using a Beta(½, ½) prior for each output's change rate and a 1% prior probability of a switch per reading. It sees no world ID, clock for the task, boundary flag, sensor roles or rule labels. The prior and observation model are engineering choices. The detector keeps the whole probability distribution but uses the single most probable length to choose evidence. Its parameters are fixed.

The inferred span limits the evidence used by the [neural writer](serna/metaplastic.py) to direct plasticity, the frequency feature used by the verifier, the concept estimator and the existing skill fitter. The writer retains its actual fast and slow weights, protection, recurrent strategy and eligibility traces. Cumulative evidence, true reading counts, all public observations, the library and the regional state also persist. A change in the inferred span does not reset anything. Existing library retrieval and the native forecast still use their own recency rules. No new task-indexed table or archive of old weights is added.

This detector can miss changes that preserve output frequencies. The [tests](tests/test_context_memory.py) include a balanced stream where the input relationship reverses halfway and the detector keeps all 80 observations together. They also check a switch after 37 observations, a stable stream, causal support within batches, state forks and independence from the hidden questions.

## Faster experiment

The [pilot](serna/memory_pilot.py) compares the original lifetime view with the inferred view on identical 18-world sequences. Three independently initialized writer expansions each serve six parallel streams. The two conditions start with identical writer weights within each pair. Each stream sees 288 readings and 90 observation events. The 2.75B regional backbone runs throughout. Its persistent parameters and the verifier's are fixed for speed. The expanded 8.61M writer gets 18 AdamW steps from later public observations. Its local writes remain active. This is a smaller follow-up to the writer-training experiment and uses a different training scope from the whole-core study.

The [grader](serna/memory_report.py) only opens the saved predictions after all runs finish. It scores a balanced binary output on 32 private inputs after 0, 1, 2, 4, 8 and 16 readings. Early gain is mean accuracy after 1, 2, 4 and 8 minus arrival accuracy. The planned primary comparison is the difference in early gain on related tasks in the final two rounds. Each of those windows contains 36 task instances across three independent runs. Individual lanes share a writer, so they are not independent replications.

After grading the first three pairs, I ran the other three seeds of the same synthetic generator at the same reduced batch size. There was no change to the prior, detector, training, test budgets or model. This checks replication with new sequences in a familiar simulator. The six-pair summary combines the two panels descriptively.

After world 18 each of the first 15 worlds gets a separate copy of the same final state. First the learner sees only that earlier world's private inputs. Then it sees four of that world's original public examples and tries the private inputs again. No test answers enter the learner. The four examples can support relearning. With no explicit cue, old and current rules can contradict one another on identical inputs. Neither score by itself establishes whether a memory was erased.

## Reproduce

Use a fresh output directory in WSL from the repository.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
out="$store/serena-memory-repeat"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m serna.memory_pilot --base "$store/serena-meta-base-20261212" --output "$out"
python -m serna.memory_report "$out"
```

To repeat the second panel and compute the combined results, continue in the same shell.

```sh
second="$store/serena-memory-second-panel"
python -m serna.memory_pilot --base "$store/serena-meta-base-20261212" --output "$second" --replicate
python -m serna.memory_report "$second"
python -m serna.memory_report "$out" --replication "$second"
```

The original forecasts, checksums, per-world updates and results are in `D:\Skynet-Training\serena-memory-pilot-20261213` and `D:\Skynet-Training\serena-memory-replication-20261213`. The first folder also contains `combined.json`. CUDA warned that cumulative sums can vary slightly across executions. The study saves measurements only. It does not activate or replace a checkpoint.
