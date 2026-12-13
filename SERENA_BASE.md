# Serena base

Studio and the custom probe, language sampler and trainer now default to the same regional generation. [The experiment inventory](SERENA_BASE_INVENTORY.md) maps earlier studies, results, negative controls and unresolved questions. The test harnesses are still available for reproducing their original comparisons.

## Active checkpoint

The [writer benchmark](SERENA_LEARNER_BENCHMARK.md) adds a native 8,612,675-parameter option for the shared metaplastic writer. The example at the end of that guide restores a particular generation on the same regional core. Expanding or restoring a working copy leaves the active selection alone.

The local generation is `D:\Skynet-Training\serena-meta-base-20261212`, available at `/mnt/d/Skynet-Training/serena-meta-base-20261212` in WSL. Its identity begins with `9e8da6451d5c`. The local pointer is `.serna/active-base.json`. Set `SERENA_BASE` to override it for a process. The weights and private session database stay outside Git. Previous chats remain associated with their original generation.

Run these commands in the repository under WSL.

```sh
source .venv-gpu/bin/activate
python -m serna.base status
python -m serna studio
```

[Studio](http://127.0.0.1:8765/) loads the model on the first turn. Introduce Serena conversationally. The first turn creates an orientation snapshot and subsequent turns update the slow matrices. The chat process never reloads the autobiography as an instruction. Silence is an allowed action. The text sampler, `python -m serna custom sample-language "Hello"`, is a forced completion diagnostic.

## How the hybrid learns

The [separate pathway experiment](SERENA_PATHWAYS.md) adds 1,920 possible directed connections between groups to the same weights. Both checkpoints omit the [archived matcher](SERENA_RELATIONAL_TRANSFER.md), its 1,108 parameters, role profiles, predictions, curiosity adjustment and paired sleep objective. The earlier world learner still has its original sensory features, within-task fitting and skill library. The experiment also checks the effect of disabling fitting and library retrieval.

The [trained group writer experiment](SERENA_GROUP_WRITER.md) enables direct signals from each group in the world learner, Studio, text study and speech replay. Its two trained writer files load over the verified parent. Neither file is active by default.

[One writer](serna/metaplastic.py) serves speech, simulated worlds and native weight edits. The controller learns soft groups of output neurons and regulates association, weakening of competing responses, error correction and an activity-dependent threshold. Repeated contradictions can loosen protection, shorten the trace of past activity and weaken opposing connections. A delayed teacher response credits activity recorded for the original prediction. The advisory verifier supplies confidence and feedback without blocking writes.

Live adaptation runs without backpropagation through the core. A local replay pass can change the predictor again while the writer stays fixed. Sleep backpropagates through the writer using later outcomes. Speech sleep includes a reset within a document when there are enough observations. World sleep includes a writer-only practice step on six sets of related lessons. [The paired comparison](SERENA_METAPLASTICITY.md) measures the effects of practice, adaptive control and carrying history separately.

The native predictor now gets one live write and one replay write per committed lesson. Each caps the absolute change to a single weight at 0.00025. The latest lesson and the archive each receive half of the replay weight when history exists. A single stream cannot act as its own independent mentor. These are provisional limits on direct writes. The separate sleep trainer can still learn from signed outcomes over multiple lessons.

## What runs where

| Operation | Active mechanisms | What survives |
|---|---|---|
| Regional inference | Six interacting regions for language, memory, reasoning, prediction, subconscious processing and monitoring. Sixteen blocks, eight groups per region, two communication rounds and up to three reasoning revisions. Group activity is learned. | Core weights, trained recurrent pathways, tokenizer with 1,024 active tokens and original sensor calibration. |
| Chat | Regional speech observations, native event state, neural confidence before feedback, fast writes, slower consolidation, retrieval, feedback to the regional state and a choice to speak, ask, reflect or stay quiet. Generated replies never become teacher labels. | Studio stores transcripts and short-term tensors per chat in `.serna/serena-base.sqlite3`. New chats of the same generation inherit 576 slow writer values plus a compressed threshold, history and protection profile. Chat state stays separate from training checkpoints and other generations. |
| Investigation | The learned reading-value policy considers neural uncertainty, familiarity, potential, disagreement and the option to stop. Only chosen readings go to the observation callback. Regional feedback, concept matching, grouped proposals and the shared writer operate on the observations. | An investigation has a local stream. A deliberate lesson commits selected observations with independent practice feedback. |
| World learning | Row and whole-task memory, behavioral indexing, revisions, consensus, conflict handling, recall, skill composition and promotion. The writer proposes changes to the native REFLECT predictor from local activity and prediction errors. A learned policy modulates their size. | The checkpoint carries 272 memories and 636 skills, revisions, the fixed decoder, stability weights, policy and three recent concept lessons. The native predictor can be scored with retrieval disconnected. |
| World sleep | Credit for recent committed observations, selective replay, continued simulated practice, wide neuron-path edits, neural verifier updates, experience selection and delayed review of transfer, recovery, retention and efficiency. A temporary decline contributes evidence without automatically undoing a write. | The original four completed cycles include the review queue, active and challenger inquiry policies, prior replay and optimizer state. Subsequent lessons queue up to three recent batches. Three consecutive nonpositive live gains trigger sleep. This scheduling threshold is provisional. |
| Teacher | A prediction is sealed before correction. The teacher can return it later with an explanation. Signed error changes the advisory write rate. The lesson then uses guided language consolidation. | The correction changes core weights in the loaded generation. Unanswered tickets and session synapses stay local to that teacher. |
| Language learning | The speech verifier modulates proposals. The writer's slow weights directly update selected final projection weights in four regions. Speech sleep differentiates through earlier proposed writes using later real tokens, then calibrates the token head. | Saved generations include the updated projection, writer, verifier and speech bank. Promotion checks require independently supplied support, transfer and retention panels. No archived speech proposal qualified. |
| Native report reader | A trained comparison head reads two fresh reports with the current regional encoder. Feedback adjusts its reliability estimate. | Only its centering vector, head and two feedback scalars are saved. The cold policy initially chooses the first report. This is a specialized reading task. |

The 2,751,406,654 core parameters include the 9,009-parameter writer. Its 2,184 persistent profile values are buffers. The verifier forecasts reliability, expected benefit and risks. It cannot certify unseen facts.

The editor addresses all 1,755 floating parameter tensors, including packed groups. Per-operation budgets still matter. Chat adapts small synaptic matrices, world sleep selects regional paths, and the full editor allows sparse changes anywhere. The subconscious does not autonomously select and rewrite all 2.75 billion parameters. Its proposed updates, protection and priorities are learned within programmed update rules. Full-gradient training has a much higher memory cost than sparse commits.

## Continue without losing state

The following commands create new directories. Use a separate output for each attempt. An ordinary study uses supplied text only, one observation per line. It runs speech sleep and guided consolidation. `--no-speech-sleep` skips the writer and token-head training for a comparison. The separate `sleep` command continues the synthetic world curriculum.

```sh
store=/mnt/d/Skynet-Training
python -m serna.base study lesson.txt --output "$store/serena-study"
python -m serna.base sleep --path "$store/serena-study" --output "$store/serena-reviewed"
python -m serna.base status --path "$store/serena-reviewed"
python -m serna.base activate "$store/serena-reviewed"
```

For conventional language pretraining, `python -m serna custom train-language --train train.txt --validation validation.txt --steps 32 --output "$store/serena-training"` reuses the active tokenizer. Add `--event-length 32 --length 64` for consecutive experiences. The trainer retains rotating plastic groups and supervised backpropagation. At the configured sleep interval and final step, a bounded sample of up to four actual training windows also teaches the shared writer and neural token head. `--sleep-every 0` disables this. The separate historical `--writer-every` option controls the older transition training exercise. A completed run produces a standalone `$store/serena-training/base` plus its ordinary report and overlays. Intermediate timed checkpoints retain the trained feedback weights for `--continue-from` against the same parent.

### Python entry points

```python
from serna.base import load_base

base = load_base()
teacher = base.teacher()
attempt = teacher.predict("The sky is")
feedback = teacher.correct(attempt["ticket"], " blue.")
base.speech_sleep(["Light scatters in the atmosphere."])
print(feedback, base.status())
```

* `base.investigate(candidates, observe, budget=16)` returns the local state, chosen indices and stop flag. The candidates are signed 12-bit input rows. The callback returns a signed output for each selected row. With at least eight observations, call `base.consolidate(state, checks, outcomes)` using at least eight distinct practice checks shaped `[1, count, 12]`. Keep evaluation questions separate.
* `base.learn(inputs, observed, checks, outcomes)` accepts batched lessons. Native prediction consolidation runs immediately. The shared writer receives delayed credit in `base.sleep()`. The same saved generation includes both kinds of replay.
* `base.reader.read(question, first, second)` and `base.reader.feedback(guess, reward)` use new reports and a scalar reward. `base.promote_speech(support, transfer, retention)` checks independent, equal-width token panels with distinct prefixes, including a beginning token. It writes only qualifying proposals.
* `base.learn_text(texts)` performs guided local consolidation. `base.pretrain_text(texts, names=...)` is an explicit gradient control. `base.editor.coverage()`, `base.editor.propose(...)` and `base.apply(edit)` expose and apply bounded direct changes. Use `base.save(new_directory)` to persist learning. Reopen the result to continue from its new identity.

## Lineage and reproduction

See the [metaplasticity study](SERENA_METAPLASTICITY.md) to reproduce the active 64-step upgrade, controls and GPU checks. The [pathway study](SERENA_PATHWAYS.md) documents the experimental branch. The earlier steps below reconstruct the preceding generations.

### Previous hybrid generation

The hybrid upgrade imports the independent writer from run A after 20 steps on 180 simulated worlds. It checks the parent identity, initial tensors and export checksums. The old writer's optimizer moments and incompatible latent traces are discarded. Other optimizer history, the bank, recorded outcomes and sleep reviews survive. Both older formats remain loadable. The check reopens the saved generation, compares writer variants, checks language scores and exercises learning on a disposable copy. Add `--activate` to the check to select the untouched on-disk generation after it passes.

```sh
store=/mnt/d/Skynet-Training
python -m serna.base hybrid --path "$store/serena-base-20261212" \
    --practice "$store/serena-plasticity-study-20261212" --seed 731 --output "$store/serena-plasticity-rebuilt"
python -m serna.hybrid_check "$store/serena-plasticity-rebuilt" \
    --practice "$store/serena-plasticity-study-20261212" --store "$store" --output "$store/recheck-hybrid.json"
```

Omit `--practice` to create an entirely fresh independent writer. The paired check requires a practiced writer and its matching export directory. It blocks both previous writer implementations during all hybrid evaluations and exercises. Historical controls use their own modules.

### Original regional generation

`python -m serna.base build "$store" "$store/serena-rebuilt"` reconstructs the archived verified regional model, the advisory learner and its selective sleep continuation, the guided native prediction branch from subject 584203 and the compatible language projection from 361921. It also imports the native report reader. Approved world changes are materialized in the regional shards. The loader retains the original sensory basis, so later weight changes do not refit the exam representation. The model uses a single stored copy of shared parameters. The manifest binds files, memory, sleep state and calibration to that generation and detects accidental mismatches. Normal loading requires no archived experiments.

The original trained material came from the overnight checkpoint and subsequent 3,200 consecutive-event updates. The import retains the original training metadata. Its legacy `training_steps` field alone understates that history. Alternates with conflicting rules, table controls, reverted previews, cached test answers, pretrained models and the former veto are excluded. See the [inventory](SERENA_BASE_INVENTORY.md) for the narrower experiments. Free-form background research, autonomous selection across arbitrary domains, fluent conversation and sustained recursive improvement remain unproven.

Run the original panels against the unmodified base with the archived evaluation data available.

```sh
python -m serna.base_check "$store/serena-base-20261212" --store "$store" --exercise --output "$store/recheck.json"
```

The fresh-process check matched every exact-answer mask for five world groups at five observation budgets with the bank disconnected. For the repeated law, exact accuracy was 43.75% at zero observations and 88.02% after 16. Language reproduced 502 of 1,024 next-token targets and mean negative log likelihood of 2.368147. These are migration checks on existing panels. They do not establish a new capability.

The disposable exercise stayed silent on the introduction, wrote 576 slow values, applied 256 guided core changes after a wrong prediction, updated 6,715 writer and 1,377 token-head parameters on observed speech, and edited 234,363 regional weights in cycle five. The world bank grew from 908 to 924 entries in memory. The exercise left the four-cycle base untouched. See `serena-base-20261212-check.json` alongside the generation for the measurements.

A separate GPU check started the regular language trainer at the active generation. It trained one step across two events, used seven later tokens for writer credit and calibrated 15 token forecasts. The temporary successor reopened with the original 908 world entries, both replay histories, four completed world cycles and 102 token calibration steps, up from 96. Peak allocated GPU memory was 7.20 GiB in that small training configuration. The temporary successor was removed after the check. The measurements remain in `serena-base-20261212-training-check.json` alongside the generation.
