# How far did Serena regress before recovering?

The [ten-cycle experiment](SERENA_WIDE_WORLDS.md) kept all regional edits throughout each run. The rule for permanent promotion had no influence on these trajectories. The [retrospective analysis](serna/world_recovery.py) reads only saved predictions. It can identify dips in performance, though it cannot locate their cause in specific brain regions or establish that an edit was necessary for a later gain.

## Previously stored skills

Using the original consolidated memories against each successive core, pooled exact accuracy started at **64.157%**, bottomed at **64.108%** in cycle 5, and finished at **64.129%**. New correct answers partly offset lost ones. At cycle 10 the core had lost 14,536 previously correct predictions and gained 13,791.

Each of 72 worlds had four observation conditions and three seeds. That gives 864 trajectories with 3,072 predictions each, including the same 24 buttons and 128 queries per button at every cycle. Each exact answer requires all 12 bits. Trajectories share models and worlds, so these are descriptive counts.

- Of 864 trajectories, 791 dipped below their starting accuracy. After the deepest dip, 533 returned to their starting accuracy at least once and 258 had no observed return. Of the 533, another 186 ended below baseline.
- For those 533 returns, the median drop was **0.195 percentage points**, the 95th percentile was **0.423**, and the largest drop was **0.814**. The median time below baseline was **two cycles**, the 95th percentile was eight and the maximum was nine. These duration estimates exclude open episodes.
- The largest recovered drop was on switch world 15051 under burst errors, seed 7. Its 2,501 correct answers fell to 2,476 in cycle 4 and first returned to 2,501 at cycle 10.

| Stored skill | Initial accuracy | Lowest accuracy including baseline | Final accuracy | Trajectories below baseline at end |
|---|---:|---:|---:|---:|
| Single switch | 76.418% | 76.344% | 76.376% | 161 / 288 |
| Parity | 74.824% | 74.729% | 74.766% | 164 / 288 |
| Conjunction | 41.229% | 41.207% | 41.245% | 119 / 288 |
| Clean | 70.631% | 70.583% | 70.604% | 115 / 216 |
| Independent errors | 54.749% | 54.701% | 54.744% | 101 / 216 |
| Rule changes | 62.470% | 62.417% | 62.445% | 111 / 216 |
| Burst errors | 68.779% | 68.712% | 68.723% | 117 / 216 |

Of 1,702,863 originally correct individual predictions, 40,399 regressed at least once. Of these, 37,140 were right again at least once, 25,863 were right at the end and 14,575 were right on all of the last three checks. A first return gives a much more generous impression than sustained recovery.

**How wrong were the recovered answers?** For each prediction, measure the largest number of incorrect devices at any one checkpoint. Among the 25,863 that were right again at the end, 25,486 (98.54%) had at worst one incorrect device out of twelve. Another 370 had two, and seven had three. Even among the 14,536 still wrong at cycle 10, 14,140 had at worst one device wrong. Small misses can persist.

## Learning from scratch on each exam

Here each writer starts with empty task memory and sees the same 32 observations per button. The expanded arm improved from 62.425% to 71.771% and the fixed core reached 71.855%. Four expanded trajectories and five fixed trajectories fell below their own initial score. All of those drops occurred in the conjunction family on seed 41 and recovered within two cycles.

The table measures the largest **drop from a prior peak** in each trajectory. This captures losses even when the model has made substantial progress from its starting point. Depth percentiles and durations in this table refer only to trajectories that returned to that peak after that dip.

| Replay | Dipped from peak | Ever returned | Median depth | 95th percentile | Largest recovered | Largest still open | Median duration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original stored skills | 864 | 296 | 0.293 pp | 0.521 pp | 0.814 pp | 0.846 pp | 4 cycles |
| Fresh, expanded | 857 | 317 | 0.423 pp | 1.120 pp | 2.669 pp | 5.013 pp | 2 cycles |
| Fresh, fixed | 850 | 310 | 0.358 pp | 1.204 pp | 2.409 pp | 4.655 pp | 2 cycles |

On world 15036 with changing rules, seed 7, the expanded arm fell from 76.79% in cycle 3 to 74.12% in cycle 5. It recovered to 77.02% in cycle 8, then fell to 76.60% by cycle 10. On noisy world 15007, seed 41, accuracy fell from a peak of 79.59% to 74.58% in cycle 10. Future recovery is unknown because observation ended there.

## Did recovery improve over time?

Compare transitions from correct to wrong in cycles 1–3 and 6–8. Each has exactly two subsequent checks. An answer can contribute multiple events. The loss rate uses all immediately preceding correct answers as its denominator. Recovery uses just the newly lost ones.

| Replay | Loss per opportunity, early → late | Right at least once in next two cycles | Right on both checks |
|---|---:|---:|---:|
| Original stored skills | 0.79% → 0.78% | 67.11% → 67.63% | 32.71% → 33.37% |
| Fresh, expanded | 2.66% → 1.70% | 36.54% → 43.16% | 20.34% → 21.61% |
| Fresh, fixed | 2.38% → 1.31% | 29.91% → 30.06% | 16.51% → 12.05% |

Expanded fresh learning recovered a larger fraction of its misses late in training, but also made more new mistakes per opportunity than the fixed control. Its two-check recovery improved by 1.27 points. Its chance of at least one return rose most for seed 41 and fell slightly for seed 7. Previously stored skills changed little on these measures. This is a baseline for replication, with no evidence that temporary losses caused subsequent progress.

## Reproduce

The largest dip uses the earliest trough on ties. Duration counts consecutive below-reference checks from the start of that episode to the first return. A dip still open at cycle 10 is censored. A return can be followed by another loss. The reference is either the initial accuracy or the best accuracy so far. No clipping or threshold is imposed.

Run on CPU from the project in the existing WSL environment. Use a fresh output directory. The archived `recovery.json` and `bit-depth.json` live at `D:\Skynet-Training\serena-recovery-10cycles`. The input predictions remain unchanged.

```bash
D=/mnt/d/Skynet-Training
.venv-gpu/bin/python -m serna.world_recovery \
  --source "$D/serena-wide-cycles" --store "$D/serena-recovery-$(date +%s)"
.venv-gpu/bin/python -m unittest discover -s tests -p test_world_recovery.py
```
