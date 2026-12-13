# Joint regional learning and delayed feedback

**The combined learner handled noisy observations better. Delayed feedback added no clear benefit on the primary test.** The neural learner beat the full rule table across the chosen mix, while the table led by 9.81 points on clean data. These are different worlds and budgets from the historical ten-cycle study. Compare the rows within this run.

| Predictor | Clean, all budgets | Mixed, all budgets | Clean at 16 | Both states right at 16 | Unfamiliar conjunction pairs at 16 |
|---|---:|---:|---:|---:|---:|
| Exact lookup | 29.91% | 29.91% | 29.91% | 0.00% | 0.00% |
| Nearest neighbor | 42.19% | 32.52% | 47.13% | 18.04% | 18.99% |
| Last eight, two-input table | 53.90% | 32.61% | 61.10% | 27.27% | 28.46% |
| Full two-input table | 69.44% | 39.22% | 95.93% | 97.11% | 91.33% |
| Original direct writer | 59.11% | 37.96% | 81.26% | 72.03% | 16.18% |
| Joint architecture before practice | 59.37% | 38.20% | 81.22% | 72.02% | 16.18% |
| Matched practice without multi-cycle credit | 59.63% | 40.30% | 81.82% | 71.19% | 13.69% |
| Joint practice with multi-cycle credit | 59.63% | 40.28% | 81.82% | 71.17% | 13.62% |

The joint learner gained 0.26 percentage points on the primary clean test (95% interval +0.11 to +0.42). Its difference from matched practice was +0.003 points (−0.014 to +0.019). On the mixed test the joint learner gained 2.08 points over its start and trailed matched practice by 0.023 points. The advantage over the full table was 1.06 points (+0.13 to +1.99). The small delayed-credit effect and numerical variation warrant replication.

At 16 observations, accuracy under independent bit errors increased from 56.64% to 65.42% and under a burst from 45.91% to 54.30%. After a rule change, it fell from 41.76% to 38.28%. The last-eight table reached 48.24% there. For paired tests, one input bit changes the action's effect and both answers must be exact. The drop on unfamiliar conjunction pairs gives no support for stronger concept transfer yet.

### Choosing experiments

| Learner | Learned selections | Random selections | Programmed uncertainty |
|---|---:|---:|---:|
| Before practice | 49.66% | 55.30% | 61.87% |
| Matched | 51.05% | 54.66% | 59.14% |
| Joint | 51.05% | 54.67% | 59.26% |

Each column gives final exact accuracy after the same four initial and four selected observations. Joint learned selections trailed random by 3.62 points (−4.97 to −2.27). With stopping enabled the joint policy used every available move in all 864 button and seed combinations. These trials give no evidence of useful selective curiosity or autonomous recursive improvement. The immediate question for the next experiment is whether predicted gains rank the actual later benefits of competing choices correctly.

## What changed

[Serena's integrated world learner](serna/world_learner.py) combines the following changes from the first cycle. The [previous ten-cycle archive](SERENA_RECOVERY.md) provides a baseline for temporary losses. The world experiment uses structured sensor events. Ordinary chat does not automatically train on messages or install experimental patches.

* **Regional communication.** Each button starts with its own neural state and writer matrices. The core now sees the difference between the writer's forecast and the observed result, as well as the result itself. All 16 layers carry state into the next observation in that stream. The six regional outputs influence the next write rate, the sensory representation and the contribution of the shared concept memory. Disagreement between the fast and slow predictions raises the probability of another reasoning pass. It does not force one. On the practice checks in this run, additional passes were rare, averaging just 0.00040 revisions per position.
* **Direct sensory information.** Preserve the signed input and its pairwise products. A learned gate adds a bounded correction from the current core's sensory readout. The neural writer and the shared concept bank use that representation. Update rates are clipped at one. During sleep the core receives bounded edits through the existing sparse writer, using practice derivatives of the sensory readout. The recurrent core passes themselves run without autograd.
* **Shared concepts.** A learned bank of 16 vectors is shared by every world, button, feature pair and output sensor. Each read depends on the observed correlations, fast and slow weights, and regional context. Its decoder contributes directly to the forecast. The training objective encourages similar representations when two relabeled versions of a practice rule are seen in different examples. Training supplies the permutation for this comparison, with no rule names or correct pair assignments. Pairwise features are a structural prior. Successful transfer to an unfamiliar operation is a separate empirical question.
* **Inquiry.** A [learned value function](serna/world_drive.py) predicts how much each candidate will improve mean log probability on separate practice examples, minus a 0.001 observation cost. A stop action has value zero. Unpredictable readings can be surprising without earning consistent progress. Practice includes random distractors. Training samples four investigations to collect experience. At evaluation the model can decline observations. The live `investigate` method calls the environment only for selected readings and returns the updated state so the caller can resume later.

## How a temporary decline is handled

The active [promotion checks](serna/plastic_hierarchy.py) now count gains and losses on the relevant evidence and retention checks. A positive net gain is required. Existing confidence, independent replication and minimum evidence requirements still apply. The [language replay filter](serna/plasticity.py) likewise allows a loss on one example when the other improves by more, subject to improving the rehearsal item. Historical reproduction scripts keep their original settings.

The [delayed review](serna/development.py) averages three successive checks. New-world learning efficiency contributes 30%, transfer 25%, retention 20%, recovery 15% and compute savings 10%. These are pilot values. A negative review puts the branch on hold while it continues to learn. A decline of at least 10 percentage points in the retention component on all three checks triggers isolation. Neither a good review nor completing a trial changes the original checkpoint. Independent confirmation is still required for a permanent edit.

In the [world trial](serna/world_development.py), efficiency averages accuracy across four observation budgets on a separate practice panel. Transfer uses three-input parity, a difficult target for a mainly quadratic representation. Retention reuses the original slow matrices with current perception, and recovery counts returns minus new losses on this panel, with a recovery counted only once per lapse. Compute savings use the change in reasoning depth divided by three, a proxy that excludes fixed model costs. Native [provisional sessions](serna/experience_session.py) without matched efficiency and compute measurements use neutral values for those terms.

## Matched experiment

The [training runner](serna/world_generations.py) starts both branches from the same 2.75B checkpoint and the same previously trained writer for each seed (7, 19, 41). Six cycles per branch use two batches of 24 practice episodes per cycle. Each batch has twelve independent rules with two relabeled views each. A row has sixteen observed transitions and 32 separate practice probes. Shared practice covers single switches, parity and three-input majorities. Each cycle edits language, memory, reasoning and prediction. The native monitor and subconscious core regions are protected. The separate writer is trainable.

Both branches train all new components and get the same actual practice observations. The matched learner replays exactly the selections made by the joint learner. Only the joint branch uses the additional delayed target for the writer's critic. After three reviews the next cycle revisits all four decisions from each row of both batches from the oldest cycle. Its target combines the individual choice's immediate measured progress with the shared score over three generations. This is coarse credit. It cannot identify which individual weight change caused later progress. There are only three delayed training updates in the six-cycle pilot. GPU reductions can cause small numerical differences even before feedback begins.

Each branch was saved separately. The three joint runs changed 1,005,691, 1,032,337 and 1,221,337 distinct core parameters. We verified exact restoration of edited rows and the original sensory readout after each run. The language guard lost at most one of 350 previously correct next-token predictions on 957 targets. At the final practice review, seeds 7 and 19 were on hold and 41 had positive net evidence. No branch was installed. The discarded first pilot in `serena-joint-worlds` used an earlier recovery reward and is excluded from all results.

The practice checks show why a single review can be misleading. The table shows changes in **new-task practice accuracy** from the starting value, in percentage points, with the final decision based on all five review components. The same practice panel contributed to feedback, so these scores cannot establish transfer on their own.

| Seed | Cycle 1 | 2 | 3 | 4 | 5 | 6 | Final rolling review |
|---|---:|---:|---:|---:|---:|---:|---|
| 7 | −0.62 | −0.88 | −1.14 | −0.36 | +0.07 | +0.23 | Hold |
| 19 | −0.42 | −0.49 | −1.63 | −1.04 | 0.00 | +0.07 | Hold |
| 41 | +1.27 | +0.91 | +0.23 | +0.03 | −0.39 | +0.16 | Eligible for further testing |

## Independent tests

The [exam](serna/world_generations_exam.py) restores each saved learner and its patches. It uses twelve new worlds at offset 30000, four per family. Each has 4,096 configurations and 24 buttons. Initial, final, matched and table controls get the same support observations. The direct writer is the original step-1,000 writer receiving lossless features without the twelve additional training updates. Every button starts with empty memory. All twelve bits must match on 128 unseen states per button, giving 36,864 predictions per condition and budget per seed. The primary endpoint averages clean accuracy after 4, 8, 12 and 16 observations. The mixed score weights clean readings, independent errors, hidden rule changes and burst errors equally.

The [inquiry test](serna/world_inquiry.py) uses twelve other worlds at offset 36000. After four initial observations each policy can examine sixteen candidate inputs and select up to four without replacement. The candidate set is rescored after every observation. Each policy only learns the outcomes of its own choices. We save every prefix, allowing both a forced four-move comparison and a comparison at the first voluntary stop, matched against the same number of random choices for that row. Later moves never affect a saved prefix. The [grader](serna/world_generations_score.py) regenerates test outcomes after all decisions are saved. Descriptive 95% intervals resample paired worlds within each family conditional on the three seeds. Twelve worlds give limited precision.

## Reproduce

Run in WSL from the project directory with the existing checkpoints, tokenizer, language data and GPU environment. The completed trial is in `D:\Skynet-Training\serena-joint-six`. The output path must be new.

```bash
set -e
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
R="$D/joint-$(date +%s)"
python -m serna.world_generations --exam --store "$R" \
    --source "$D/serena-subconscious" --checkpoint "$D/serena-verifier/regional-verified"
python -m serna.world_generations_score --store "$R"
python -m unittest discover -s tests
```
