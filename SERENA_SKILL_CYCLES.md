# Skill formation, recall and sleep

This experiment uses Serena's custom regional checkpoint, its learned writer, its inquiry policy and both trained heads of its neural verifier. The world task is to predict all twelve output bits after observing changes in a synthetic device. A fresh stream starts with no prior activations or conversation. The only persistent task-specific support available at exam time is the saved weight library.

## Results on the 2.75B regional model

The development run in `D:\Skynet-Training\serena-skill-cycles-537217` exposed a problem with restudy. On fixed observations, the selective branch held 100% on A through sleep 3 and dropped to 82.55% after studying A again and sleeping. Some new versions matched the same observations as earlier versions. The old single-match rule then suppressed recall. This motivated the consensus check. The following runs used a fresh draw in `D:\Skynet-Training\serena-skill-cycles-742921`.

### Can Serena form a two-condition rule?

Probe seed 519713. Each task changes three outputs. All twelve outputs must be correct together. The same writer, verifier and input sequence are used on both sides with an empty library.

| Observations | Grouping disabled | Grouping enabled |
|---|---:|---:|
| 8 | 29.60% | 30.90% |
| 16 | 41.45% | 65.19% |
| 32 | 38.50% | 97.61% |
| 32, restart with slow weights only | 39.93% | 97.66% |

Checking every possible input at the reset sensory gate found 69 of 72 changing output rules exactly represented in slow weights and 59 stored as portable skills. Only 189 of 216 outputs that should remain unchanged were correct on every possible input. Twenty of 24 whole tasks were exact across the entire alphabet. At 32 observations, switch and parity scores stayed at 100% and 99.96% with either setting.

The gain appears before the new sleep training. The programmed search for cooperating features accounts for a substantial part of the result. This experiment alone says little about learning to learn.

### Does the library help on a fresh stream?

Study seed 743052. Four worlds provided 96 study tasks. The writer stored 96 whole memories and 165 distinct portable skills. A further 12 proposals revised existing skills, 100 were redundant and 11 were held back. Each row below grades 9,216 answers. The local table fits only the eight current observations. The history table also uses all of the study and promotion data.

| Exam | Empty bank | Whole memories and skills | Local table | History table |
|---|---:|---:|---:|---:|
| Same rules, new inputs | 50.74% | 100.00% | 51.12% | 100.00% |
| Two old conditions, one new | 50.09% | 54.00% | 50.18% | 57.88% |
| Withheld conditions | 49.76% | 47.20% | 56.98% | 45.67% |

Whole memories matched all 96 repeats and none of the other tasks. Portable skills supplied 85 rows on the new combinations and 35 on withheld conditions. The combination gain was positive in all four worlds, including +5.50 percentage points on conjunctions overall. The unfamiliar score fell in every world, especially on switches (−6.25 points overall). These are four draws under one learned bank. They show that reuse can help and that borrowed answers can still interfere on an unfamiliar task.

### Does sleep improve the learner?

Seed 742921. Both branches grew from 766 to 891 slots in four sleep cycles. Each had 192 practice choices, 36 replay examples, ten accepted component proposals from failed whole tasks and one update with delayed credit. Both retained 384 of 384 A answers on fixed observations after restudy. At the same endpoints, switching to single-match recall reduced that to 370 of 384. Both also scored 100% on B. The support examples distinguish A from B.

| Final writer on the original core with an empty library | 4 observations | 8 | 12 | 16 | Mean |
|---|---:|---:|---:|---:|---:|
| Starting writer | 17.84% | 42.64% | 64.06% | 75.00% | 49.89% |
| Selective replay | 18.68% | 41.15% | 63.61% | 74.93% | 49.59% |
| Uniform replay | 18.36% | 41.41% | 63.67% | 75.00% | 49.61% |

Including the learned gates yielded 49.66% and 49.64% respectively. Neither branch showed faster learning overall. On the hidden-selector tasks, choosing observations beat random choice by 4.27 and 3.54 percentage points averaged over budgets 4–8. Final accuracy at eight observations was only 21.09% and 22.40%. Both development reviews found no net benefit. These are small studies from one parent. The original core was restored and both experimental endpoints were saved separately.

### Does it carry over to language?

The separate text test excluded 64 prior verifier calibration windows from 64 documents. Neither proposed adapter earned promotion. Forcing the skill into use on the eight transfer checks changed mean log probability by −0.00017 nats, compared with −0.00012 for the scrambled control. The baseline and fresh recall arms each answered 12 of 32 final-token questions correctly with zero retrievals. The tiny sample and lack of retrieval leave general language learning unresolved.

## What changes during experience

* **Forming a skill.** The writer makes a local update after each observation. Starting at eight observations, `skill_circuits.py` fits up to four cooperating sensory features per output. Each added feature must explain residual error. The available features include individual inputs and pairwise products. A learned pair of gates blends the proposal into fast and slow weights. Matching pursuit, its thresholds and its initial evidence prior are programmed. The learner gets no task family, sensor assignment or correct exam output. This is a specialized bias for these worlds.
* **Confidence.** The neural verifier predicts reliability before observing feedback. It sees the grouped proposal and can moderate the change. It cannot veto or reverse online learning. Sleep trains confidence on separately graded practice. A failed promotion leaves the current draft available.
* **Borrowing.** After four distinct observations, the learner checks its library again after each new reading using the latest sixteen readings. A complete memory must agree with every observed output. Up to six exact whole matches can contribute together when every row has cosine similarity above 0.95 to their mean or is identically blank across the group. Otherwise portable response rows can compete for a new destination. Support for both signs and an ambiguity check limit which rows take effect. The recall gate mixes weights into the current read without overwriting either local weight bank. A contradiction can remove that contribution immediately.
* **Choosing an observation.** Disagreement between competing predictions and the local writer changes both the inquiry features and the priority of available actions. In practice Serena commits to an action before the trainer grades it and five sampled alternatives on separate practice probes. The fixed-budget exam requires four choices from sixteen previously unseen candidate inputs. It tests the value of selection. It cannot establish spontaneous curiosity.
* **Promotion.** Whole matrices and individual output rows are graded independently. A failed task can yield usable components. Practice holds back eight probes for transfer and eight for retention. The [existing thresholds](SERENA_SKILL_MEMORY.md#when-serena-writes) apply to storage. A new slot is also tested through ordinary recall on the same practice stream and marginal wins and losses are logged. Forced restoration and successful natural recall are distinct results.
* **Duplicates.** The index compares predictions over all 4,096 possible input states at the two limits of the sensory gate. It uses no outcome labels. When a sign changes across the interval it conservatively keeps separate weight versions. A stronger equivalent proposal can become a new revision if its normalized margin improves by more than 0.05. Older files and revisions remain readable. A count of stored slots includes legacy duplicates.

## What changes during sleep

The writer gets credit from the change in the local draft. A second loss measures what the recalled weights added or cost on the same draft. Inquiry uses the observed change in assisted accuracy and the alternative choices evaluated in practice. Earlier reads also affect recurrent state, so the within-step scores only isolate the immediate contribution. A separate no-library trajectory starts from an empty stream for the delayed writer assessment. After three reviews the next update can use delayed feedback. This is a shared generation score, with no claim of causal attribution to one neuron.

The selective arm rehearses local writer decisions from the last three generations. It assigns priority to mispredicted gains, newly lost or gained answers, confident mistakes, recall disagreement, novelty and successful feature combinations. Half the budget is random. The uniform arm draws the full budget at random. Both arms see the same starting weights and bank, task draws, action budget, update count and number of replay examples. Their selected observations can diverge. Only local writer transitions are replayed. There is no full rerun of the original recurrent experience during rehearsal.

Each final branch stores the learner, a numbered chain of regional patches, the versioned skill bank and `sleep.safetensors`. The sleep file contains practice tensors, optimizer state, inquiry history and pending review credit. Only resuming training needs it. It stays separate from the bank used for inference. The source archive is still required. On continuation the edit counts in `results.json` cover the segment starting at `edits_from_cycle`.

## How the checks work

* The composition probe compares identical observations with the grouped proposal disabled and enabled. Each family contains 24 tasks and 2,304 unseen full-state questions. The exhaustive 4,096-input check includes study inputs and measures functional coverage separately.
* A separate study learns an empty bank from 32 observations and 16 promotion checks per task. The history table can fit all 48 examples. In each exam all arms get eight observations. They predict 96 new states per task. A repeat keeps the laws, a remix reuses two predicates plus a new one, and the unfamiliar panel uses withheld predicates. Each neural arm starts a fresh stream.
* The four-cycle comparison first measures the parent, studies A, then runs sleep 1. Before sleep 2, B reverses one of three outcomes. Sleep 3 carries on with new practice. Before sleep 4 Serena studies A again on fresh states. Scores after B and the second A include their respective sleep updates. A separate hidden-selector family requires a choice between two sources using a third input. Neither A nor B teaches these selectors.
* Each progress exam has twelve tasks per family and 32 questions per task. Questions repeat across checkpoints for paired measurement. Their answers never enter optimization, promotion or inquiry. The active and random arms pay the same four-observation budget on top of four initial readings. Empty-bank and local-table controls follow the same selected inputs. Fixed random versus fixed random without recall measures retrieval independently of changes to the inquiry policy. Retention records losses, new wins and which original answers returned, relative to both the first A study and the last checkpoint before B.
* The final single-match control disables consensus on exactly the same learned checkpoint. The isolated writer check resets the original core and verifier, empties the library and compares the starting writer with each trained writer alone and then with its learned gates. It grades 4, 8, 12 and 16 observations on separate draws of switches, parity, conjunctions and hidden selectors. Individual rules can recur across independently generated draws.
* The separate text check excludes earlier verifier calibration windows. It grades natural retrieval, forced application and a scrambled adapter on the same probes before deciding whether to save a speech skill. The world library cannot answer text questions.

## Running the comparison

Run from the repository in WSL with the existing advisory archive and a new output path. The first command also runs the independent studies. The second continues just the selective branch to six total cycles.

```sh
base=/mnt/d/Skynet-Training
.venv-gpu/bin/python -m serna.skill_cycles "$base/serena-advisory" "$base/loops-reproduction" \
  --library "$base/serena-skills-934117/library.safetensors" \
  --seed 742921 --cycles 4 --batch 12 --tasks 12 --diagnostics --probe-seed 519713 --history-worlds 4
.venv-gpu/bin/python -m serna.skill_cycles "$base/serena-advisory" "$base/loops-extended" \
  --resume "$base/loops-reproduction/selective" --cycles 6
```

Read `probe.json` for composition, `history/results.json` for the table controls, `speech.json` for text, and each branch's `results.json` and `isolated.json` for transfer and learning speed. `comparison.json` summarizes both arms. The top-level `complete.json` records successful restoration of the original core.
