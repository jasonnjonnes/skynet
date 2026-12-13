# Check the published scores

Run `python evidence/score.py` from the repository root with Python 3.10 or newer. The script checks coverage of the specified seeds and panels, rejects duplicate keys and recomputes exact counts from the decisions. The unit of replication is the curriculum seed. Multiple answers within one curriculum share learning history.

## Rule learning

Each [rule row](rules.csv) identifies a seed, one of six streams, one of six consecutive lessons and a study budget. The 32 digits in each cell follow the same test query order. A one represents a positive score on the focal channel. Compare each digit with the corresponding target. Read this CSV as text to preserve leading zeros.

The [original grader](../serna/lesson_grade.py) selected the focal channel privately from all twelve predictions. The export keeps just that channel. The correlation column is recomputed from the public [lesson generator](../serna/recall_lessons.py) with the [boundary-aware baseline](../serna/lesson_baseline.py). See the [study report](../SERENA_NATURAL_LEARNING.md) for observation budgets and controls.

## Command comprehension

Each [command row](commands.csv) holds a seed, held-out item number and condition. Values are actor, action and patient IDs. All three have to match. The writer column is the awake learner. The sleep column is a separate replay condition.

| Condition | When the first vocabulary was tested |
| --- | --- |
| `live` | After 800 demonstrations using the live matrix |
| `restart` | From the saved persistent matrix and fixed codebook in a separate CPU process |
| `after_l2` | In the live stream after another 800 demonstrations in a second vocabulary |
| `all80` | Separate 400-demonstration course with no isolated names and all 80 objects available |

The [course generator](../serna/grounded_world.py) fixes the exam for each seed. The [language report](../SERENA_GROUNDED_LANGUAGE.md) describes the grammar and what each learner could observe.

## Provenance

These are extracted decisions from the December 13, 2026 runs. The parent regional generation begins `9e8da6451d5c` and the writer lineage begins `7ed3c35119fd`. The [exporter](export.py) checks source file digests against the local study manifests, regenerates targets and reads the saved persistent matrices again on CPU to check the restart predictions. It exports no training examples or parameters.

With the original study folders available and the [CPU dependencies](../QUICKSTART.md) installed, the extraction command is

```sh
python -m evidence.export "$RULE_STUDY/random" "$LANGUAGE_STUDY/trial" ./new-export
```

The two CSV files suffice to audit the reported counts. Independent reruns of training or of the weight reload require the historical artifacts.
