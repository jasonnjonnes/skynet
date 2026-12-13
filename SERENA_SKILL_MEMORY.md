# Expandable skills and memory promotion

This records the first experiment. See [Skill formation, recall and sleep](SERENA_SKILL_CYCLES.md) for the current read path, independent promotion, grouped writes and replay. The commands here now exercise that updated learner. Archived results below used the earlier rules.

The regional world learner now carries learned weight matrices between independent streams. It can restore a complete device or combine individual learned response rows at new output positions. Storage, promotion checks and matching are programmed. The writer learns the weight values. The saved core and its optimizer remain unchanged during the recall experiment.

## Results on the regional checkpoint

Two new draws of 12 worlds each used the same 2,751,404,360-parameter regional checkpoint, learner seed 7, twelve prior regional edits and both trained verifier heads. Each draw learned its own library from scratch. The following values are percentages of fully correct states over 55,296 questions per row.

| Tasks | No library | Memory alone | Skills alone | Both | Local table | Table with study history |
|---|---:|---:|---:|---:|---:|---:|
| Repeated | 49.46 | 76.83 | 55.16 | 76.67 | 52.34 | 99.83 |
| Recombined | 50.52 | 50.52 | 53.75 | 53.75 | 52.31 | 56.93 |
| Unfamiliar | 50.07 | 50.07 | 49.82 | 49.82 | 53.64 | 44.77 |

The primary result was 1,783 additional exact answers on recombined tasks. Every world improved on that measure. No complete memory matched these tasks. The two libraries applied 231 and 237 portable rows respectively. Each run improved by 3.2 percentage points, with paired 95% intervals of +2.37 to +4.11 and +2.42 to +4.08 points. Those intervals resample worlds under a fixed library. They do not capture variation across trained checkpoints.

The gains came from single switches and parity. On recombined conjunctions, accuracy slipped from 29.73% to 29.18%. The table with the same study history scored 47.20% there. On unfamiliar tasks overall, Serena lost 138 exact answers. This is evidence of limited weight reuse with some interference. It does not establish improved learning rates over generations or superiority to a table.

| World seed | Memories accepted | Skills accepted | Whole memories recalled on repeats | Recombined gain | Unfamiliar change |
|---|---:|---:|---:|---:|---:|
| 934117 | 193 | 573 | 191 | +3.22 points | −0.21 points |
| 1399471 | 194 | 576 | 192 | +3.23 points | −0.29 points |

The development draw used seed 870231. The first comparison stopped on a mismatch between separately recomputed CUDA states. Reloading its saved library and branching from a single live state produced 42.29% on unfamiliar tasks versus 49.96% without retrieval. Replaying the revised evidence checks on those saved development states gave 50.07%. The two results above use only the later, previously unused draws.

The separate speech check used 512 observed tokens and eight documents each for transfer and retention. Neither proposed adapter improved on the promotion checks. No speech entries were accepted. Both fresh-session branches answered 12 of 32 final-token questions correctly.

## Continuing from a saved library

In a new process, the first 766-entry bank passed the parent fingerprint check. One ordinary sleep generation used seed 37 and two batches of 24 new practice tasks. The learner made 192 inquiry decisions, retrieved 66 skill rows and no full memories, trained the verifier from step 32 to 34, and accepted 26 memories and 56 skills. The new checkpoint contained 848 entries. The saved learner and library were loaded again against the same updated core. The active weights and retention outcomes matched. The fixed practice efficiency score moved from 42.58% to 42.51% and remained 42.51% on reload.

This check establishes that the bank can expand during the normal learner update. It does not isolate the contribution of those new entries. It was a single generation with no delayed credit yet. The paired world comparison above measures the effect of retrieval in isolation.

Local run directories under `D:\Skynet-Training` are `serena-skills-934117`, `serena-skills-1399471` and `serena-skills-sleep`. The last directory holds the updated learner, bank and regional edit. The original archive is still required to reconstruct its parent.

## What survives

| Stage | What it holds | When it is used |
|---|---|---|
| Live stream | Fast and slow weights, regional state, verifier traces and observed transitions | A reset clears them all |
| Memory | A copy of a complete slow matrix | A fresh learner must recover correct states after a reset. A unique match on the new observations restores the matrix |
| Skill | A single learned response row from an accepted memory, stored in a canonical position | Additional transfer and retention checks are required. A new task can recruit that row at another output |

The world library stores tensors, their normalized keys and opaque identifiers. It carries no transcript, task index, ground-truth rules, answer key, hidden state or optimizer trace. The file is bound to the effective core, writer, verifier, policy, sensory encoding and bridge. World and speech weights have different shapes and separate libraries. The speech path uses an observed prefix to retrieve regional adapters.

## When Serena writes

During regular continual sleep, both training arms get separate banks. Each practice task supplies 16 observations, including four chosen by the inquiry policy. Of 32 further practice inputs, 16 train the learner. The other 16 are reserved before any inquiry ranking or training loss is computed. Eight check transfer and eight check retention. Corrected practice grades can score a candidate during sleep. They never enter the live observation stream. Development checks and external exams cannot promote anything.

The memory test starts an empty stream with only the proposed slow weights. At least 75% of studied states must be exactly correct with minimum per-output verifier confidence of 0.50. A skill has to vary on support and pass at least 75% of independent transfer checks with confidence of 0.60. Both require an improvement over blank predictions, a meaningful retention baseline and positive net gains after retention losses. Retention compares against the same task's pre-reset learner on fresh inputs. It does not measure lifelong retention across unrelated domains. A failed check leaves the live writer alone.

Every generation saves an immutable `skills-<seed>-<arm>-<cycle>.safetensors` next to the learner and edit files. The bank is rebound to that generation's fingerprint after the model changes. Each stored candidate must still agree with new evidence before reuse.

## When Serena reads

After eight distinct observed inputs, the learner compares stored weight predictions to the observed changes. A whole memory must match every output. Otherwise it tries individual response rows. Matching rows must agree in direction, each changed response must have at least two observations of each sign, and at most one visible sensory channel may perfectly explain the pattern. Ambiguous evidence leaves the live weights in place. This last check uses the world's existing signed features and pair products. It is specific to this sensor representation.

Recall updates fast and slow weights for selected rows. Unselected rows retain their learning gradients. The next observation can revise recalled weights. Only distinct evidence counts toward eligibility, and the learner retries streams that initially lacked enough distinct readings.

## Reproduce the comparison

From the repository in WSL, choose a new output directory for each run.

```sh
base=/mnt/d/Skynet-Training
.venv-gpu/bin/python -m serna.skill_study "$base/serena-advisory" "$base/skills-replay-a" --seed 934117 --worlds 12 --batch 96 --language
.venv-gpu/bin/python -m serna.skill_study "$base/serena-advisory" "$base/skills-replay-b" --seed 1399471 --worlds 12 --batch 96
```

To exercise ordinary continual training with an existing bank, the following command runs two practice updates, trains the inquiry policy, previews a regional patch, then checks that a freshly loaded learner reproduces the saved weights and development scores. The original bank and archive remain available.

```sh
.venv-gpu/bin/python -m serna.skill_study "$base/serena-advisory" "$base/skills-next" --sleep-from "$base/skills-replay-a/library.safetensors" --seed 37 --batch 24
```

Reopen the resulting learner with `open_learner(archive, continuation=base / "skills-next")`. The continuation includes its own bank. The loader verifies its parent fingerprint and restores the regional edit together with the new writer, verifier and policy.

To start another session using a saved bank, reconstruct the same checkpoint and supply its library.

```python
from pathlib import Path
from serna.skill_checkpoint import open_learner

base = Path("/mnt/d/Skynet-Training")
bank = base / "serena-skills-934117" / "library.safetensors"
with open_learner(base / "serena-advisory", library=bank) as (net, table, space):
    state = net.empty(1)
    # Feed actual observations with net.observe(state, x, y, table).
    # To expand the bank, call net.promote(state, table, review_x, review_y)
    # on independent practice checks, then net.skills.save(a_new_path).
```

## What the comparison measures

Each run first studies 288 tasks from 32 observations each, with another 16 readings reserved for promotion. The bank is saved, then reopened with fresh streams. Each exam supplies eight observations per task followed by 96 unseen queries. A question is correct only when all twelve output bits match. Within a run, all eight input pools for study, promotion, support and exam are disjoint by role. Tasks within the same role can share inputs. No identifiers, family labels, matching candidates or query answers are provided to the writer.

The no-library, memory-only, skill-only and combined arms branch from exactly the same live writer state. The combined arm uses automatic recall. Ordinary lookup, nearest-neighbor and a fitted local two-input table use the eight new observations. The stronger history control also fits a two-input table on every study task and reuses full rules or individual response functions. The two-input prior suits these synthetic tasks particularly well.

Repeated tasks have identical laws and new inputs. Recombined tasks use two previously studied conditions at changed destinations plus one new condition. Another studied task may independently have used the same condition at that destination. No complete recombined law appeared in study. Unfamiliar tasks use only withheld features within each family. See `plan.json` for overlap counts, `results.json` for per-world scores and paired bootstrap intervals conditional on the study library, and `complete.json` for restoration status.
