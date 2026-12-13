# Serena's native verifier

**Verdict**. Keep the verifier experimental. In 72 new simulated worlds it protected the learner from a burst of corrupted observations. On reliable evidence it rejected some useful changes. The speech check exposed a separate problem. The verifier accepted all 15 repeatedly supplied wrong associations.

## What is in the checkpoint

The new local checkpoint is `D:/Skynet-Training/serena-verifier/regional-verified/`. It contains 2,751,404,360 parameters across 11 weight shards, the model configuration, index and tokenizer. It combines the regional core with its 30-minute language overlay, the original 6,715-parameter writer from seed 7 at 1,000 attempted updates and a new 16,836-parameter decision network. The writer used for packaging was fixed in advance. Experimental sleep-trained copies are stored separately. Loading the bundle and its tokenizer in a fresh process produced a byte-identical speech report to loading the same weights with the original tokenizer cache.

This is a local implementation of structured decisions. It uses no TypeSafe Jev weights, API, or external judge. The native writer and verifier are registered modules with separate weights. Online sessions freeze both. The verifier sits outside the six regions editable by the writer. A session uses reversible regional adapters. The base weights and chat defaults remain unchanged.

[Review code](serna/verification.py) summarizes changes in the proposed weights and the scores of the four observations under the original and proposed fast and consolidated matrices. It computes four probabilities from 64 measurements. Each measures a specific proxy for improvement, damage, generalization to different inputs, or improvement after resetting to slow weights. At review time the network has no test keys or future observations. Training detaches its inputs so the writer cannot train the verifier through backpropagation. The two networks still depend on shared observations, so they can be wrong together.

The mean of predicted improvement, generalized improvement, durable improvement and one minus damage must reach 0.51 for a commit. This cutoff was chosen using practice validation only. Below 0.41 the change is rejected. In between the verifier defers. Both rejection and deferral restore the full prior state, including counters, traces and short-term memory. This first version does not queue deferred proposals. The decision network is small. Gathering evidence in the regional path is more expensive, requiring 20 forward calls for a batch of four observations, including before/after comparisons.

## What improved

The protocol in `plan.md` was saved in the run directory before the primary test. Three original writer seeds (7, 19 and 41) started each task with empty memory. Each world had 4,096 states, 24 buttons and 16 observations per button. The learner predicted all 12 bits on 128 unobserved configurations per button. This is 221,184 predictions per seed and condition. Independent simulation supplied the scoring key. The [exam](serna/verification_exam.py) locked the decisions before the [grader](serna/verification_grade.py) compared them to that key.

| Observations | Original writer | Random veto | Native verifier | After uniform replay, verifier off | After verifier feedback, verifier off |
|---|---:|---:|---:|---:|---:|
| Clean | 80.63% | 77.70% | 78.23% | 81.36% | 81.36% |
| 5% independent output bit corruption | 52.85% | 48.78% | 51.58% | 68.42% | 68.46% |
| Hidden rule change at a variable time | 38.76% | 37.36% | 38.49% | 37.59% | 37.62% |
| 25% corruption on observations 9 through 12 | 39.14% | 59.06% | 63.32% | 60.70% | 61.16% |
| Equal-weight mean | 52.84% | 55.72% | 57.91% | 62.02% | 62.15% |

The random control permuted approval decisions within each batch and four-observation interval. It accepted the same number of updates as the verifier. With verification, mean exact accuracy improved 5.06 percentage points against accepting everything and 2.18 points against matched random rejection. Paired 95% bootstrap intervals were 4.69 to 5.44 and 1.86 to 2.49 points. Worlds were resampled within rule family, conditional on these three seeds. The gate's effect versus accepting everything varied from +0.37 to +8.18 points by seed. The overall advantage came entirely from the burst condition. For the consolidated branch alone, mean exact accuracy went from 54.29% to 59.19%.

Over 82,944 decisions, the verifier accepted 71,484, rejected 5,066 and deferred 6,394. Comparing each candidate with its own starting point on hidden questions, it blocked 9,455 of 31,947 harmful edits and blocked 1,841 helpful edits. It still admitted 22,492 harmful edits. Here harm means any net drop in exact correct counts for that button. Training uses smoother loss and regression targets, so the labels do not align perfectly with this audit.

### Was the writer better after sleep?

The [sleep study](serna/verification_feedback.py) made three matched copies per seed. Each received 96 batches of 16 tasks with the same observations, compute budget and loss. All received measured gains and losses on unseen practice examples, including penalties for damaging edits. Feedback increased the relative training weight of rejected proposals threefold and deferred proposals twofold, then normalized each batch. The shuffled control reassigned those weights to other proposals. In all cases, the measured outcome determines reward direction. The judge's opinion alone cannot make a bad proposal a positive training example.

On fresh worlds with verification off, the three averages were 62.02% with uniform credit, 62.15% with feedback and 61.97% with shuffled feedback. The feedback advantage over uniform replay was -0.011, -0.006 and +0.409 percentage points for the respective seeds. Almost all progress came from the extra practice. There is no repeatable evidence yet that the verifier teaches the writer a better strategy.

The [longer check](serna/verification_paths.py) used 32 clean observations per button and 6,912 sequences with no true intermediate states supplied. At action 30 the original writer scored 56.45% and the guarded writer 56.74%. The interval for their difference spans zero. After replay, feedback scored 63.44% and uniform training scored 63.46%.

### Does the corruption have to come at the expected time?

The [exploratory timing check](serna/verification_timing.py) used 36 more worlds and moved the exact same pattern of corrupt bits through each history. The last condition selected a random start for each button. This follow-up was added after reviewing the primary results.

| Location of bad observations | Original | Original + verifier | Feedback-trained | Feedback-trained + verifier |
|---|---:|---:|---:|---:|
| None | 79.84% | 77.74% | 80.76% | 80.78% |
| 5-8 | 65.56% | 62.31% | 68.32% | 68.34% |
| 9-12 | 38.97% | 62.29% | 59.68% | 72.92% |
| 13-16 | 14.78% | 66.82% | 55.67% | 77.54% |
| Random start | 51.98% | 61.22% | 65.33% | 69.63% |

The outcome depends strongly on timing. Late errors leave little chance to recover by observing more evidence. This check does not isolate why the combination helped, since it did not include the uniform-replay writer with a gate.

## What the model saw

[Verifier training](serna/verification_cases.py) used 30,720 structured proposals from independent small tasks with 7, 8, 10 or 12 input bits. Each used 40 future practice queries. Two query groups, split by one input bit, measured whether the fast matrix improved mean log probability in different configurations. Damage meant losing previously exact predictions on more than 5% of all queries. The slow score compared both consolidated matrices. This tests within-task generalization and immediate reset, with no claim of cross-domain reasoning or long-term skill retention. Conjunction rules were absent in practice. A separate 10,240 structured proposals were used for validation.

[Speech practice](serna/verification_speech.py) added 256 examples drawn from a different set of people, place names and phrasings than the historical test. Some observed tokens were swapped. The labels measured changes in first-token probability on a related, unrelated and rephrased cue, plus a rephrased cue after reset. On 64 validation examples the verifier's mean squared probability errors were close to a constant-rate predictor. Rare names can share tokenizer prefixes, and predicting one token does not identify a full word.

The [full-core check](serna/verified_regional.py) reused 15 historical associations as a continuity check. Four consistent examples were supplied in a separate memory for each association. The matched edits improved reworded target probability slightly, by 0.00652 nats of average negative log likelihood. No target ranked first. All 15 matched and 15 shifted-label edits were accepted. A consistent wrong observation and a correct observation can look equally convincing without an independent reference. The verifier cannot serve as a factual authority. Removing all edits returned the original logits exactly.

## Reproduce the experiment

From the repository with the existing CUDA environment, use a fresh output directory and the original local source checkpoints. Running just the last regional check on the existing unified model requires its bundle and the repository code, with a new output directory.

```bash
set -e
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/verification-repeat-XXXXXX")
S="$D/serena-subconscious"
C="$D/serena-short-trials/clean.safetensors"
python -m serna.verification_speech --store "$P" --source "$S" --cache "$C"
for stage in cases feedback exam
do
    python -m "serna.verification_$stage" --store "$P" --source "$S"
done
python -m serna.verification_grade --store "$P"
python -m serna.verification_paths --store "$P" --source "$S"
python -m serna.verification_timing --store "$P" --source "$S"
python -m serna.verification_package --store "$P" --source "$S" --cache "$C"
python -m serna.verified_regional --store "$P/standalone" --checkpoint "$P/regional-verified"
python -m unittest discover -s tests
```

For a session, load the checkpoint with `serna.custom_io.load_checkpoint`, call `model.eval().requires_grad_(False)`, and create `session = model.verified_learner(metadata["active_tokens"])`. Start with `session.empty(batch_size)`. Pass four pairs of a prompt reader and observed token IDs to `session.verified_update(observations, prior)` and carry forward only the returned memory. The tokenizer is available through `serna.verified_regional.checkpoint_tokenizer`. No training or remote model is started during this call.

The run directory is `D:/Skynet-Training/serena-verifier/`. See `calibration.json`, `verification-report.json`, `verification-paths.json`, `verification-timing.json`, and `standalone/verified-regional-v1.json`. The initial speech data collection was stopped under GPU memory pressure before it produced any examples. The successful run used an 80% CUDA allocator limit.
