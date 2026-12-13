# Skynet research log and operator notes

These historical notes cover multiple generations of Serena and the earlier
MatMul-Free comparison. Paths, proposed experiments and defaults refer to the
machine and revision used for each run. For a new checkout, start with the
[overview](README.md) and [CPU walkthrough](QUICKSTART.md).

Skynet studies whether a model can learn from experience and improve how it learns. **Serena** is the [integrated regional model](SERENA_BASE.md). Studio, the custom probe, sampling and language training use the active local generation by default. The trained neural confidence verifier is native to Serena. MatMul-Free, external judges and the model-free recall experiment remain separate controls.

The [experiment inventory](SERENA_BASE_INVENTORY.md) records the evidence and limitations of the earlier studies. See [the base guide](SERENA_BASE.md) for what survives a restart, how to continue training, and how to reproduce the migration checks.

The [writer generation benchmark](SERENA_LEARNER_BENCHMARK.md) measures whether Serena gets better at learning new rules. It transplants successive 9,009-parameter and 8,612,675-parameter writers onto the same unchanged regional core, then checks learning speed, retention and whether letting the writer choose future experiences helps.

The [continuous world benchmark](SERENA_CONTINUOUS.md) follows the expanded writer through 18 successive worlds with all learning state intact. It compares the benefit of recognizing a familiar relationship with how quickly Serena learns a genuinely new rule.

The [memory interference pilot](SERENA_MEMORY_INTERFERENCE.md) tests whether estimating which experiences still belong together improves learning in changing environments. It also measures access to earlier rules with and without reminders.

The [sensory recall pilot](SERENA_CUED_RECALL.md) tests whether part of a familiar input can reactivate previously learned weights without an outcome, a task label or additional training.

The [recollection and curiosity study](SERENA_RECALL_CURIOSITY.md) connects human memory research to a reanalysis of when extra details helped Serena recall an earlier rule.

The [natural learning comparison](SERENA_NATURAL_LEARNING.md) tests Serena's writer against Adam, SGD and a correlation baseline, then measures memory-guided inquiry after clearing the session.

The [grounded language trial](SERENA_GROUNDED_LANGUAGE.md) compares learning from demonstrations, speaking, restart retention and second-language interference against Adam, simple associations and dictionary controls.

The [English curriculum](SERENA_LANGUAGE_SCHOOL.md) combines reading, teacher corrections, conversation, direct writes to regional weights and delayed writer practice. Its exams measure whether the passage helps Serena answer a question.

[Multi-turn comprehension](SERENA_RECEPTIVE.md) uses Studio's live memory in the curriculum. The teacher checks the effect of one earlier write by replaying the rest of a conversation without it. Matched stories test whether a change in roles changes Serena's interpretation.

The [language and comprehension trial](SERENA_DEVELOPMENTAL.md) combines regional backpropagation with separate sleep training for the writer and verifier. It saves a new generation, reloads it and repeats the held-out exam without changing the active model.

The [short-term recall experiment](SERENA_LEXICAL_RECALL.md) adds a learned, optional way to recall a recent word in Studio. Its tests compare exact replies, independent rankings and the decision to stay silent on the same observed stories.

The [active generation](SERENA_BASE.md) uses the metaplastic hybrid. The [pathway experiment](SERENA_PATHWAYS.md) changes only the temporary connections between groups. The [earlier relationship matcher](SERENA_RELATIONAL_TRANSFER.md) is archived. Its scores include an engineered matching routine.

In the [relay and valve worlds](SERENA_RELAY.md), retained weights helped on questions that depended on a shared mode switch. When the inlets moved, Serena still responded to the old sensors. Testing every combination showed little overall improvement over starting with empty memory.

[Training the group connections](SERENA_GROUP_WRITER.md) compares the same hybrid with and without direct inputs from all 48 neuron groups. The connected arm reduced next-token loss but made the same choices as the base on 48 held-out examples, including 24 plumbing questions.

[Removing the plasticity ceiling](SERENA_UNCAPPED.md) restored gradients to two controls. After resetting both models, paired practice reduced answer bias slightly. The connected writer solved both sides of one pair out of 48 across the two transfer panels. Removing lesson memory changed none of its 96 graded preferences.

The [hybrid writer with adaptive plasticity](SERENA_METAPLASTICITY.md) remains the base writer. Serena learns how strongly to respond to errors, when to protect a connection and when to reopen it. In its separate evaluation, the writer reached 48.40% exact accuracy on 96 simulated worlds. The [previous hybrid](SERENA_HYBRID_COMPARISON.md) reached 46.92% with equal additional practice. The clearest improvement was retaining corrections. Carrying the learning profile alone did little for a new task.

The intended loop is to choose or receive a goal, research and practice it, adapt during the work, verify changes, and use that evidence to improve the next learning attempt. The experiments below test individual parts of that loop. A self-improving system remains a research goal.

[Core learning and transfer](SERENA_CORE_LEARNING.md) tests which predictions survive after disconnecting the library. It compares native forecast updates and regional language changes against direct training.

[Skill formation, recall and sleep](SERENA_SKILL_CYCLES.md) covers the skill library, fresh-session tests and repeatable comparisons with random replay and a table given the same study data.

[The first expandable skill library](SERENA_SKILL_MEMORY.md) describes the earlier single-match experiment and its saved banks.

[Neural confidence and feedback](SERENA_NEURAL_VERIFIER.md) describes the active recurrent verifier. It forecasts answer reliability before feedback and advises the writer after an observation. It has no veto. World sleep trains it on separate, checked practice outcomes.

[Does Serena learn faster after sleep?](SERENA_CONTINUAL.md) follows three learners over six more generations. It compares updating the curiosity policy with keeping its starting weights, checks retention and transfer, and includes a small text adaptation test against AdamW.

[Can Serena tell which experiment will help?](SERENA_INQUIRY.md) compares learned estimates of the value of a reading with random selection, programmed uncertainty and table controls. It also measures how often the learner orders two interventions correctly.

[Joint regional learning](SERENA_JOINT.md) combines recurrent regional feedback, shared concept memory, intrinsic rewards for inquiry and delayed evaluation of a learner's updates. It includes a matched-experience control and fresh world tests.

[How far did Serena regress before recovering?](SERENA_RECOVERY.md) measures the depth, duration and persistence of setbacks in the previous ten-cycle run, including cases that never recovered during observation.

[Learning speed, stability and exploration across ten cycles](SERENA_WIDE_WORLDS.md) compares the same writer with and without regional core edits against lookup, recent memory and learned tables on 72 new circuit worlds.

[Answer confidence, delayed learning and world teachers](SERENA_EXPERIENCE.md) compares immediate rejection, keeping every proposal, and provisional learning. It includes the 72-world replication, controlled teacher visits, a calibration study, and reading experiments on the full model.

[Delayed corrections and regional weight changes](SERENA_PLASTICITY.md) compares functional neuron groups with individual writes, evaluates temporary and durable learning separately, and tests reversible changes across all 16 layers.

[Can a native verifier protect learning?](SERENA_VERIFICATION.md) tests a unified checkpoint with a protected edit verifier, a control that blocks changes at random, and a separate test of what the writer learns from feedback.

[Can the subconscious beat a lookup table?](SERENA_SUBCONSCIOUS.md) compares a learned weight updater with simple memorization and rule learning on previously unseen configurations. It also tests reversible edits in the full regional model.

[Learning transition rules in small worlds](SERENA_WORLDS.md) tests recurrent prediction, transferring a learned weight updater to unfamiliar worlds, autonomous exploration and memory after restart.

[Learning which words belong together](SERENA_NEURAL_SCOPE.md) tests a neural reader on regional token states, including a live comparison of identifying a device directly and following it through a location.

[Which statement does "not" change?](SERENA_SCOPE.md) measures how well the regional model and experimental memory readers handle the same words with different meanings after a restart.

[When should Serena trust an observation?](SERENA_CONTEXT.md) tests how a memory controller handles conflicting reports, reworded evidence and misleading cues.

[Learning from memory write outcomes](SERENA_FEEDBACK.md) tests whether a small controller adapts when previously reliable evidence starts producing mistakes.

[Learning speed after prior practice](SERENA_LEARNING_CURVE.md) compares matched new tasks, recall and a separate experiment that estimates which observations to trust.

[Transferring a property across two facts](SERENA_TRANSFER.md) tests the copper wire example, invented relationships and false inferences after a restart.

[Two-fact recall after restarting](SERENA_TWO_FACTS.md) includes a working car-location demo, the optional memory hooks inside regional reasoning, and controlled tests of when to take a second step.

[Memory transfer experiments and a local demo](SERENA_MEMORY_TRIALS.md) cover unfamiliar locations, replay, learned feedback suppression and the first integration with the regional speech head.

[Short regional trials and research](SERENA_RESEARCH.md) cover the order-loss diagnosis, matched feedback experiments, restart tests and the current limits of the experimental memory writer.

## Run the foundation today

From the project directory, use Python 3.9 or newer. On Windows, substitute `py -3` for `python3` if needed. These commands use the standard library and run on a CPU.

```sh
python3 -m serna run --run-id carry-demo --episodes 3 --seed 7 --steps 1
python3 -m serna run --run-id carry-demo
python3 -m serna status --run-id carry-demo --events
python3 -m serna run --run-id reset-demo --episodes 3 --seed 7 --condition reset
python3 -m serna compare carry-demo reset-demo
python3 -m unittest discover -s tests -v
```

The first command stores a cue and exits. The second starts a fresh process, reads the saved state, and finishes the three episodes. Each episode presents a cue, a distraction, and a recall question. The deterministic fixture should score `3/3` for carry and `0/3` for reset. This verifies checkpoint plumbing, intervention timing, and scoring with a backend whose behavior is known in advance.

The default database is `.serna/runs.sqlite3`. Use `--db PATH` on both `run` and `status` to choose another. `--steps` limits the number of new steps for the current invocation. A finished run remains available for inspection. Use a fresh `--run-id` for a new experiment, and reuse an existing ID to resume it. `--events` includes observations, answers, and Jev’s reference answers for inspection.

## Use Skynet Studio with Serena

With the [active regional generation](SERENA_BASE.md) and GPU environment installed, run this from the repository in Ubuntu WSL.

```sh
source .venv-gpu/bin/activate
HF_HUB_OFFLINE=1 python -m serna studio
```

Open [Serena](http://127.0.0.1:8765/) and introduce yourself. Tell Serena who she is, why she’s here and what you want her to work toward. That conversation is the startup autobiography. The model receives each new message once and may stay silent. Studio saves the transcript, recurrent state and writer memory in `.serna/serena-base.sqlite3`. A new chat starts with fresh short-term state and inherits consolidated matrices for the same generation. Use `--base PATH` for another complete generation or `--checkpoint models/mmfreelm-2.7b` for the older pretrained control.

## Run the two-track learning experiment

The first split test uses a simulated world with two devices. Each device assigns outputs to six markers according to a rule that varies between episodes. Serena observes trials, handles unrelated interruptions, and chooses whether to report when time passes. Training and test rule permutations are disjoint. The evaluation asks about each marker using a different sentence, and checks the earlier device's rule again after Serena learns the later one.

Both tracks train the same recurrent conscious and subconscious modules and action selector. The scratch track starts from random weights and learns to encode public text features. The pretrained track extracts frozen representations of those same inputs from MatMul-Free 2.7B and SmolLM2-360M. On each observation, the subconscious gates a rank-one weight update to the shared prediction layer based on the observed outcome. The report decision sees a summary of the writable weights. Each track runs the test encounters with both active and disabled weight updates. The learning events provide supervised outcomes and report timing, so the action test measures a learned ability to stay quiet or initiate a report in this environment.

Run each command separately in Ubuntu WSL from the project directory. The pretrained track uses CUDA to extract frozen representations. The trainable layers run on CPU in both tracks.

```sh
source .venv-gpu/bin/activate
HF_HUB_OFFLINE=1 python -m serna split train scratch --output .serna/split-001/scratch.safetensors
HF_HUB_OFFLINE=1 python -m serna split train pretrained --output .serna/split-001/pretrained.safetensors
python -m serna split evaluate .serna/split-001/scratch.safetensors .serna/split-001/pretrained.safetensors
```

The last command starts a fresh process. It restores the learned and writable weights and presents only the new probes. Reported counts include new rule accuracy, earlier rule retention, reports on ready ticks, and responses withheld during interruptions. This is a small test of the learning mechanism. Larger scratch pretraining, end-to-end adaptation of the pretrained backbones, JEPA, and the sleep cycle are later experiments. Feature extraction and CPU training time are recorded separately. The benchmark treats both backbones' prior pretraining as given.

## Build the full custom Serena model

Serena has 2,749,479,496 parameters. Each of 16 recurrent layers divides 1,536 channels into six cooperating regions. Language receives stronger token input, memory receives recalled weights, reasoning receives prior recurrent state, prediction receives the expected observation, the subconscious receives a recurrent summary, and the monitor receives prediction error. These are input biases. Every region sees language and can contribute to any task. The names describe hypotheses about useful roles.

Each region contains eight groups. A group's low-rank projection carries information and produces excitation. Activity above a learned threshold plus local and network-wide inhibition opens its wider computation. Zero, one or many groups can fire for each token. The model skips inactive rows of each wide projection. Every layer runs two rounds with the same weights. Directed connections let a group's output change activity in another region on the next round. A dense recurrent path also mixes the regions. There is no separate router, domain ID, prescribed winner count or hand-assigned math group. Sparse execution still incurs indexing, synchronization and kernel costs.

The action policy can wait, reflect, speak, ask, defer or investigate. An action-conditioned predictor and monitor estimate future observations and progress. The subconscious controls a rank-one write to session memory. Recall combines all memory slots by key affinity. The `Step.skill` field identifies the preferred memory slot only. `model.idle(state)` advances one internal event without speech or a memory write. A caller must initiate each idle event.

### Internal reasoning loop

After the regional layers produce an initial hidden draft, a shared review module can revise it up to three times per token. The current reasoning and prediction channels query evidence from the current and earlier positions in the original sequence. A learned projection compares that evidence with the draft prediction. The mismatch, monitor, subconscious and reasoning channels determine the update and a learned continue score. A position that stops keeps its chosen draft. Only that selected draft reaches the output heads and the single optional memory write. This is an internal refinement mechanism. The separate event-level `REFLECT` action remains a policy prediction.

Use `model.observe(..., max_revisions=0)` for the direct baseline. Use `max_revisions=1` through `3` to bound review, or add `force_revisions=True` to test a fixed depth. `step.reasoning.depth` reports the selected count for each token. Inference can exit the loop when every position has stopped. Other positions in the batch can keep computing after a given token stops.

Training computes all candidate drafts, including those after a predicted stop. The next-token target is available only to the loss. A continuation is rewarded if a later draft reduces token loss by more than 0.01 nats per extra revision. The auxiliary objective adds 0.25 times the average draft loss and 0.05 times the binary decision loss. Padding and unsupervised targets are excluded. The language report records `tokens_by_revision_count` in order from zero to three.

Existing regional checkpoints load with an initially closed continue gate so the old learned predictions remain intact. A subsequent language training run can train that gate and the revision weights. New regional checkpoints include the module from initialization. The original one-skill architecture has no review module. The existing 600-step comparison predates this change. Its results do not measure reasoning quality.

### Plasticity and evidence

- [Human working-memory imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC4577153/) found a combination of stable modular structure and flexible interactions. Serena tests a fixed regional layout with variable group participation. Imaging alone cannot specify a neural network learning rule.
- [Human motor cortex stimulation](https://pubmed.ncbi.nlm.nih.gov/10686179/) found timing-dependent plasticity. [Research on delayed reinforcement](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2018.00053/full) discusses eligibility traces in animal experiments. Serena records a source region's first-round activity multiplied by the destination's subsequent change, averaged over positions and layers. The trace decays by 0.85 per event. Calling `model.apply_feedback(state, verified_gain)` consumes the trace and returns a new state with signed adjustments to 30 directed connections, bounded to +/-0.25. Callers must supply one independently measured gain per stream. Snapshotting preserves both trace and adjustments. The original state supports rollback. These changes stay within the session.
- [Homeostatic plasticity research](https://pmc.ncbi.nlm.nih.gov/articles/PMC3249629/) motivated a small training penalty for consistently overactive or underactive groups. Language training adds 0.02 times the mean squared deviation of soft activation frequency from 0.30, excluding padding. Both constants are engineering choices. Real firing frequencies appear in `report.json` under `activation_by_task`. Labels only partition these measurements after the forward pass.

### Checkpoints and experiments

The shipped initializer uses seeded random weights. It spreads the initial recurrent half-lives across 2 to 512 token steps, initializes group projections randomly, and starts the online write gate at a low strength. The resulting checkpoint starts at training step zero. Its probe checks the real tensor graph and state round trip.

```sh
source .venv-gpu/bin/activate
python -m serna custom inspect
python -m serna custom init --output .serna/serena-regional
python -m serna custom probe --checkpoint .serna/serena-regional --device cuda
```

The full checkpoint uses sharded BF16 Safetensors. `--size tiny` creates a test instance of the same architecture. The independent outcome used by the monitor during training comes from the environment or Jev. `CustomSerena.training_losses` exposes causal next-token, action, JEPA, monitor, and activity regulation losses so their weights can be tuned against matched experiments. The local tokenizer command fits a separate byte-level BPE tokenizer from selected text files.

```sh
python -m serna custom tokenizer path/to/corpus.txt --output .serna/custom-tokenizer.json
```

Older `serena-recurrent-v1` checkpoints load through the legacy graph. Keep their overlays with their original base. Use fresh output directories and a new tokenizer or compatible token vocabulary for the regional model.

Run the small controlled experiment with `python -m serna.regional_probe --steps 1500 --seeds 7 11 19`. It trains all parameters on synthetic single-word answers using a vocabulary built from training data. Each held-out pair contains two prompts whose facts require different answers. Each prompt ends before the answer. The model predicts over the full training vocabulary from a fresh state. The controls replay another same-length prompt's activity, disable explicit inter-region messages while retaining dense mixing, or silence all local groups. The replay preserves total activity across the evaluation batch. Compare both-answer accuracy and loss as well as individual accuracy. Changes in firing alone do not establish useful specialization.

#### Initial regional experiment

The three seeded runs above each used 1,500 optimizer steps, 24 examples per step and 96 held-out questions in 48 pairs. Every prediction had 71 vocabulary entries available. No answer or candidate list was supplied. Each seed used its own train and evaluation split. Results are pooled over runs. All interventions happened at evaluation on the same trained weights within each run.

| Condition | Correct out of 288 | Both correct out of 144 pairs | Mean cross-entropy |
| --- | ---: | ---: | ---: |
| Before training, normal activity | 0 | 0 | 4.287 |
| Trained, normal activity | 56 | 12 | 2.061 |
| Same-length shuffled firing | 39 | 5 | 2.621 |
| Explicit messages disabled | 66 | 15 | 2.058 |
| All local groups silenced | 31 | 0 | 2.968 |

All 36 groups fired at least once in each trained tiny model. Active fractions ranged from 31.6% to 33.8%. Normal accuracy varied from 11 to 27 correct out of 96 across seeds. Shuffling raised loss for all three seeds. This supports sensitivity to input-specific activity. It leaves task specialization and the benefit of explicit messages unresolved. A useful next control is to train from the same initial weights with explicit messages disabled throughout. These runs did not evaluate the full checkpoint, long-term memory or feedback-based updates.

### Train and sample language

Supply separate training and validation text files with one document per line. The trainer fits a tokenizer on training text or restores the prior tokenizer when continuing. Every language update trains shared recurrence, tied token embeddings, regional input projections, low-rank paths, thresholds, inter-region links and the internal reasoning loop. The separate action policy, action forecast and outcome heads receive no supervision from this text objective.

#### Regional plasticity on one GPU

- **Activity and learning have separate budgets.** Local excitation determines which groups fire. On CUDA the trainer packs the wide matrices once. With Triton 3 on the tested RTX 3060 (compute capability 8.6), the full BF16 model uses one GPU grid across regions for each projection. The GPU ranks firing rows and skips empty 64-row tiles. Both communication rounds and the global loss remain intact. The PyTorch fallback groups active rows into slices for sparse exchanges of at least 96 rows in the busiest group, and pads short or dense exchanges. These heuristics affect execution only. Backward recomputes intermediate activations during training. Set `--token-limit` to split batches while preserving the gradient per supervised token. A single sequence always stays intact.
- **Rotating weights.** All 768 wide groups are eligible. By default four have FP32 master weights and optimizer state at a time. Every eight updates one seat favors the least visited groups. Other seats use a moving estimate of activation times loss gradient, discounted for previous visits and protection earned during consolidation. Rotation discards those local Adam moments. The shared optimizer persists. Set `--plastic-groups 0` to freeze wide matrices. The report distinguishes visits from measured changes in stored precision. This is an adaptation of the memory tradeoff in [BAdam](https://arxiv.org/abs/2404.02827).
- **Memory.** Every prefix forms a key from learned word embeddings and adjacent associations. The complete observation supplies the write address. A normalized residual write corrects the selected slot and caps its norm. Idle events keep memory intact. The mechanism still needs empirical validation for semantic recall across rephrasings.
- **Replay and sleep.** A training-only queue retains up to 512 examples. Difficulty, regressions on repeated examples, prior replay counts and verified writer signals affect selection. Sleep runs on a plateau after a cooldown or at `--sleep-every` steps (default 64, zero disables it). Roughly every third attempt favors writer examples. A candidate gradient update starts with empty runtime memory and changes only the selected core groups. Useful writer outputs can supply an auxiliary soft target alongside the grounded answer. Acceptance requires lower loss on the rehearsed item and lower combined loss across a transfer example and an older example. Other proposals roll back. These local controls are separate from validation and cannot establish generalization.
- **Language mix.** With `--dialogue TRAIN VALIDATION` and both reading files, each ten updates include four conversations, four prose windows, one paired question and one natural reading question. Only answer positions count on reading tasks. Update fractions differ from token fractions. `--quick-eval` scores held-out next-token predictions and skips generation and full writer probes.
- **Persistence.** Load the base checkpoint with a complete run directory. Keep the tokenizer, report, shared weights, optional writer and indexed `groups/` directory together. Hourly snapshots use `--hours 8 --checkpoint-minutes 60`. Continuing restores weights and starts new optimizers, replay history and rotation statistics. Base checkpoint files remain unchanged.

For the language-first corpus, install DuckDB in the data preparation environment. Place the [SmolTalk Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) splits in a folder as `train.parquet` and `test.parquet`. Run `python -m serna.language_mix --parquet PATH --output .serna/language-mix` after preparing the story and foundation corpora. This includes arithmetic and geometry excerpts, FineMath and science-keyword matches from FineWeb-Edu. Exact normalized duplicates are removed with validation taking priority. This filter cannot detect all near duplicates or errors in the source text.

#### Profiling regional training

Use the original story corpus, tokenizer and regional base to compare two disposable runs on CUDA. These commands train in memory and write timing reports only. Use new output names for repeats.

```sh
python -m serna.regional_profile --padded --steps 100 --output .serna/profile-padded.json
python -m serna.regional_profile --steps 100 --output .serna/profile-adaptive.json
```

Both use the same batches of eight 64-token windows in two microbatches by default (`--microbatch 4`), four rotating groups and the reasoning loop. Writer and sleep updates are disabled for isolation. Steps 6 through 9 use CUDA events, and steady throughput starts at step 10. Times in `inclusive_ms` overlap. For example, the forward time includes the blocks and their wide projections. `padded_rows` counts all rows under full padding, including active rows. On PyTorch, `executed_rows` counts rows sent to the wide projections. On Triton, `tile_rows` includes padding in each final nonempty tile. The profile includes cold start and compilation in total time. The optional GPU path requires a working Triton compiler, and the PyTorch fallback needs no Triton install. Compare loss as well as speed because BF16 matrix multiplication can round differently across shapes and affect later group selection.

For short stories, `--microbatch 8` in the profiler corresponds to `--length 64 --batch-size 8 --token-limit 512` in the trainer. On the 12 GiB RTX 3060, 100 updates with 45,761 supervised targets took 45.57 seconds with parallel projections and the full optimizer, versus 119.24 seconds on the prior padded path with two passes per update. With two passes the parallel path took 59.83 seconds. Loading, validation, writer training and sleep are excluded. Larger microbatches can change the homeostasis term, which depends on batch averages.

Regional language training keeps the full checkpoint embedding and optimizes only the rows used by the tokenizer. The input and output share these rows. This saved 557 MiB at peak and reduced the same 100 updates to 43.66 seconds with identical recorded losses. An optional `--fused-scan` on the trainer and profiler uses a Triton recurrence on supported GPUs. It took 40.12 seconds, but changing the order of floating-point operations changed the optimization trajectory and final validation loss rose from 5.461 to 5.542 in that trial. The profiler also supports `--full-embedding` to reproduce the previous optimizer footprint and `--fused-adam` to benchmark the shared optimizer separately. These timings cover one short run each.

Normal language runs also log the interval rate, CUDA reserved memory and device free memory alongside peak allocations. Interval rates include time spent on writer updates, consolidation, validation and checkpoint saves since the last progress line.

#### Training across consecutive events

Set `--event-length 64 --length 128` in `custom train-language` to train two consecutive speech events per prose or conversation window. The default keeps each window as a single event. A batch row always represents one source example. The trainer starts each row with empty state, carries the differentiable per-layer history, subconscious state, memory and prediction into the next chunk, then discards the state when the window ends. It never treats a different row or the next shuffled example as a continuation. A fixed token boundary can fall inside a sentence or turn. Answer-only reading batches retain their original format.

Every valid next token contributes once to language loss. A second term, weighted by 0.05, measures cosine error between the predicted observation and the detached, padding-masked representation of the following chunk. The next chunk is unavailable when its prediction is made. Training includes the predictor and the subconscious GRU. With `--writer-every`, the existing writer optimizer also handles gradients from later events to the consolidation GRU and its input projection. Its independent fact-writing task still runs at the requested interval. The monitor and action policy remain frozen. The report records transition counts, average cosine error and nonzero gradient counts under `learning.consecutive`. A nonzero gradient alone says nothing about whether the signal helps.

Continue from a completed overlay with the same reading split seed. The trainer starts new optimizers and replay history. With consecutive events enabled it offsets the batch-order seed by the preceding run's step count. The new language file carries predictor and GRU weights. Earlier overlays without these modules use the base values. Use a smaller batch or a shorter window if memory is tight. The graph spans every chunk in a window.

To compare the starting and final checkpoints on the same passages, run the two stages in separate processes. Use a fresh result directory. The data directory contains `train.txt`, `train-dialogue.txt`, `validation.txt` and `validation-dialogue.txt`.

```sh
for stage in record recall
do
  python -m serna.event_eval "$stage" --before "$START" --after "$END" \
    --data "$DATA" --seed "$SEED" --output "$RESULTS"
done
```

The continuation test scores only the last 64 next tokens of each 128-token input. It compares real feedback against zeroed or shuffled feedback while preserving each example's own recurrent history and memory. The generation tests ask about two different people in the same passage and separately score novel wording. The memory test records only fast weights from the fact. A fresh process tries the correct, swapped and empty memories, without the passage. It scores free answers first and uses gold-versus-foil likelihood as a separate diagnostic.

#### Testing what survives a passage

With a trained regional overlay and its **original training seed**, run the following diagnostics. The seed reproduces which synthetic reading examples were reserved. Earlier timed snapshots require the seed from the launch command.

```sh
python -m serna.region_audit --language "$OVERLAY" --seed "$SEED" \
  --validation "$HELD_OUT_DIALOGUE" --output .serna/region-audit.json
python -m serna.question_probe --language "$OVERLAY" --seed "$SEED" \
  --dialogue "$HELD_OUT_DIALOGUE" --output .serna/question-probe.json
```

The audit temporarily suppresses explicit links, recurrent history or the wide projections, one at a time. Other regional mixing remains. It measures next-token prediction and the first differing token of paired answers, supplying only any prefix shared by both answers. The evaluator ranks both answers after Serena predicts over the full vocabulary. Forced revision scores use the same initial draft.

The question probe asks about two different people in each fixed passage. It scores complete greedy answers without answer prefixes, comparing question-first, question-last and repeated questions. A separate linear classifier fitted to training examples tests whether the name can still be read from the hidden state. It never supplies inputs to Serena. The optional dialogue test scores the same suffix tokens across a single event and several event boundary conditions. These probes do not update the checkpoint.

In regional `Event.SPEECH` calls the prior state of each layer now goes only to that layer. The previous top layer is no longer broadcast into every reasoning token. Prediction and subconscious feedback into each token use a fixed gain of 1/16, selected on short split-window tests. The writer still receives the original prior. Memory lookup, action selection, and other event types retain their respective paths. To reproduce the earlier cross-event computation, pass `handoff="legacy"` to `observe`. The `direct` diagnostic removes the extra broadcast while keeping full-strength feedback. These options leave checkpoint tensors unchanged. Carrying a state through two parts of one text does not demonstrate persistent learning after a restart.

The optional `--lookahead` head predicts a second future token from a causal draft, inspired by [multi-token prediction](https://proceedings.mlr.press/v235/gloeckle24a.html). The head is discarded after training. Compare modes with `python -m serna.regional_trial --size tiny --steps 60 --seeds 7 11 19 --output .serna/trial.json`. Run from a checkout with the original story corpus and language tokenizer. Compare held-out loss against both supervised tokens and elapsed training time. Include replay and control passes when accounting for compute.


```sh
python -m serna custom train-language --checkpoint .serna/serena-regional \
  --train .serna/language-data/train.txt --validation .serna/language-data/validation.txt \
  --output .serna/regional-language-001 --device cuda
python -m serna custom sample-language --checkpoint .serna/serena-regional \
  --language .serna/regional-language-001 --device cuda "Once upon a time,"
```

Continue from the saved language weights with a mix of stories, short SQuAD passages, and paired questions about locations and recipients. For each held-out pair, the question stays the same and a change in the passage changes the correct answer. The report includes generated answers and separate scores for both items in a pair, single questions, and short SQuAD passages. Use the v1.1 training and development JSON files. [SQuAD dataset](https://rajpurkar.github.io/SQuAD-explorer/)

```sh
python -m serna custom train-language --checkpoint .serna/serena-regional \
  --continue-from .serna/regional-language-001 --output .serna/regional-language-002 \
  --train .serna/language-data/train.txt --validation .serna/language-data/validation.txt \
  --reading-train .serna/language-data/train-v1.1.json \
  --reading-validation .serna/language-data/dev-v1.1.json \
  --steps 1800 --learning-rate 0.00023 --device cuda
```

The writer dry run presents the same passage with and without a rank-one write to its runtime skill memory. It compares the probability of the correct answer and a distractor, restores the earlier fast weights while retaining the other event state, and checks the resulting logits against the writes-disabled control. A gate uses a differently worded answer prompt to decide which simulated edits to keep. Each trial starts in fresh runtime state and leaves the checkpoint files read-only.

```sh
python -m serna custom probe-writer --checkpoint .serna/serena-regional \
  --language .serna/regional-language-002 --device cuda
```

The regional writer sees a pair of passages that reverse roles. Its question arrives in a fresh state carrying only the proposed fast weights. The two passages imply opposite correct answers to the same question. The loss rewards content discrimination, penalizes blank predictions and discourages collapsed writes. The gate learns from measured gold and distractor margins relative to empty memory. The regional writer trains the memory projections, gate and subconscious transition. The standalone rollback probe above is a separate same-session diagnostic.


```sh
python -m serna custom train-writer --checkpoint .serna/serena-regional \
  --language .serna/regional-language-002 --output .serna/regional-writer-trained-001 --steps 500 --device cuda
```

Add `--writer-every 4` to `train-language` to alternate four ordinary language updates with one counterfactual writer update. The two objectives step their own parameter groups. Both commands save the learned writer as a separate overlay that `probe-writer` can reload.

### Test recall in a fresh session

Run the two commands separately. The first presents a fact followed by two unrelated events and saves only the writable memory matrices. The second starts Serena in a new process and generates open-ended answers with empty, restored, and conflicting memory. The report also includes answers from the original session after the distractions and answers when the passage is replayed in the new process. The three fresh-session memory conditions receive the same question-only text.

```sh
python -m serna custom experience record --checkpoint .serna/serena-regional \
  --language .serna/regional-writer-trained-001 --artifact .serna/regional-experience-001 --device cuda
python -m serna custom experience test --checkpoint .serna/serena-regional \
  --language .serna/regional-writer-trained-001 --artifact .serna/regional-experience-001 --device cuda \
  > .serna/regional-experience-001/report.json
```

### Compare both full checkpoints on independent tasks

The local comparison uses the two 600-update story overlays in `.serna/legacy-matched` and `.serna/regional-stories-4`. Each comes from `python -m serna.compare_stories` with `--microbatch 4`. The comparison checks their tokenizer, training example digest, settings and step counts. It also checks the original architecture's final accuracy and loss against the earlier `legacy-stories-4-restart.json` run. Keep that reference report in `.serna`.

Run from the project directory with the CUDA environment activated. Use a fresh destination for each comparison. Each recall command starts a new Python process.

```sh
for model in legacy regional
do
    python -m serna.compare_tasks "$model" measure --output .serna/task-suite
    python -m serna.compare_tasks "$model" recall --output .serna/task-suite
done
```

- `skills.json` and `reading.json` contain predictions before any writer updates. Math, code, reading and tool tasks require generated responses. The workflow simulator offers all twelve commands at every step. Educational prose is measured separately by next-token prediction.
- `contrast.json` rescored the paired passages after generation. For each question, the scorer compares the log loss of two candidate endings. Both versions of a passage must favor their own ending to pass the pair. Candidate scores are diagnostic and are excluded from free-answer accuracy.
- `writer-0.json`, `writer-32.json` and `writer-64.json` evaluate the same held-out examples before and after two rounds of supervised writer training. Training uses different examples. Only the memory key, value, write gate and read projection can change. The test measures changes against no write, rollback and swapped memory. Check the wrong ending's loss alongside the correct ending's loss. A gain on both can indicate a general shift in output probabilities.
- `recall-initial.json` and `recall-adapted.json` compare recall before and after the writer updates. Each observation is followed by two distractors. Only the fast-weight matrices transfer between sessions for each fact. The fresh process reloads the corresponding fixed model and writer. Its controls include empty memory, conflicting memory, and the fact supplied as text.

The experiment tests supervised learning of a memory update rule. Stronger evidence of recursive improvement would require the learned writer to improve subsequent learning across new tasks, with independent verification, retention checks and repeated runs.

### Train general language skills

The skills pilot mixes educational prose, MBPP Python solutions, GSM8K worked math, checkable short exercises, and demonstrations from a local tool simulator. Every simulated task receives the same twelve tools. The tool evaluation executes the model's generated commands, returns observations from the simulator, and scores the completed workflow.

Put `educational.txt`, `mbpp-train.json`, `gsm8k-train.jsonl`, and `gsm8k-test.jsonl` in the data directory. The prose file uses one document per line. The two JSONL files use GSM8K's original fields. Use the full MBPP split's training rows as a JSON array.

```sh
python -m serna custom train-skills --checkpoint .serna/serena-regional \
  --language .serna/regional-writer-trained-001 --data .serna/skill-data \
  --output .serna/regional-skills-001 --steps 1200 --device cuda
```

### Train the subconscious to select core edits

The editor has three low-rank adapters that target separate recurrent output projections. Math, Python, and tool-workflow examples seed the three adapters. The selector sees the prompt's hidden state. On each controller update, it learns from the change in answer loss and exact token match produced by applying each candidate against a no-edit control. During generation it can pick one adapter or use the core without an edit.

Each cycle runs one core update, one adapter update, and three selector updates. The report compares free generation with and without the selector and includes a separate held-out comparison of all candidates.

```sh
python -m serna custom train-editor --checkpoint .serna/serena-regional \
  --language .serna/regional-skills-001 --data .serna/skill-data \
  --output .serna/regional-editor-001 --minutes 30 --device cuda
```

Use `custom sample-language --use-editor` with the saved run to enable the selector for a prompt. The sample reports the chosen projection's layer or a null value when Serena uses the core without an edit.

### Separate MatMul-Free wake/sleep experiment

The wake/sleep command is standalone. In an explicit awake trial, Serena compares a proposed patch with the currently approved patch. A candidate must pass a task the current version failed, preserve the retention check, and get approval from the separate SmolLM2 verifier. The verifier sees the reference evidence and compares the two responses in both orders. Failed proposals leave the approved patch in place.

After three consecutive trials without an accepted improvement by default, the run enters sleep. Sleep replays recorded edit outcomes and updates the subconscious selector. The MatMul-Free weights, patch banks, and verifier stay fixed. The session snapshot contains the approved edit map, editor weights, and recent replay data.

Start the experiment explicitly when ready.

```sh
HF_HUB_OFFLINE=1 python -m serna.sleep_loop run --episodes 12 --plateau 3 --sleep-steps 48
```

The separate answer command decodes one response from a saved session using its approved patch for the selected domain.

```sh
HF_HUB_OFFLINE=1 python -m serna.sleep_loop answer --domain math "How many are 7 plus 5?"
```

### Remaining architecture work

1. **Test regional specialization.** Compare learned firing against matched shuffled activity, group silencing and a separately trained dense control. Test each region on different task families. Compare delayed signed feedback against reversed and absent feedback. The pretrained comparison can still pair SmolLM2-360M with MatMul-Free.
2. **Add memory.** Test recent exact recall, consolidate selected experiences into concept records with provenance, and index saved skill weights by task and compatible checkpoint. Give each memory mechanism its own fresh-session test.
3. **Close the learning loop.** Establish a reversible core adapter that can train, save, reload, and improve held-out answers. Give Jev paired cases to score proposed edits and check earlier skills. Use those results to train the subconscious during sleep and compare its next round of edits with a fixed controller.
4. **Add self-directed research.** Introduce bounded tasks and source collection after Jev can score the outcomes. Let the system practice and research between user turns, then test what the weights retain in fresh sessions.

## Goals and evidence

| Question | Measurement | First credible result |
| --- | --- | --- |
| Can the 2.7B core continue after a restart? | Compare an in-memory pause with a disk save and fresh-process restore on the same suffix | Restored behavior matches in-memory behavior within a documented tolerance |
| How much useful context survives recurrence? | Compare intact state with reset state at several distraction lengths | Carry improves held-out recall and goal completion at measurable delays |
| Can a nonverbal controller help recover a goal? | Compare learned vectors with no signal, shuffled signals, and a text reminder | A learned signal improves held-out scores relative to matched controls |
| Can curiosity spend compute better? | Compare targeted practice with randomized practice under equal budgets | Targeted practice yields more verified improvement per GPU second |
| Does the core learn a new skill from a research episode? | Reload the learned weights into a fresh process and score unseen problems with retrieval and research tools disabled | The learned weights improve transfer over the starting weights and clear a regression check |
| Can memory preserve meaning across sessions? | Test recent exact recall and delayed recall of the same event's meaning, with a separate weights-only condition | Recent words are recoverable and the delayed memory supports accurate paraphrases and related questions |
| Can the controller get better at updating the core? | Compare pre-sleep and post-sleep controllers on new learning episodes with matched starting weights and budgets | The updated controller produces more verified transfer per unit of compute |

In this project, continuous processing means a process that can advance its own work and resume an ongoing recurrent stream. An idle process waits for its next event or scheduled tick. Nonverbal communication means exchanging numeric representations through a defined model interface. Conscious and subconscious are names for components in the design. The experiments measure observable behavior, and the question of subjective experience remains open.

## Project structure

```text
skynet/
  README.md             Blueprint, experiment protocol, and home PC runbook
  serna/
    __main__.py        run, status, compare, and probe commands
    studio.py          Local model interface and durable user sessions
    studio_ui/         Browser interface assets
    split.py           Two-track training, online updates, and restart scoring
    split_features.py  Shared inputs and frozen pretrained feature extraction
    custom.py          Recurrent core, sparse skills, online memory, JEPA, and action policy
    custom_io.py       Custom checkpoints, local tokenizer training, and device probe
    experiment.py     Backend interface, toy backend, recall task, and Jev scorer
    runtime.py        Bounded stepping, durable checkpoint, and SQLite event log
    mmfree.py         Local 2.7B core, recurrent backend, and candidate scoring
    controller.py     Activation-to-embedding interface and zero-vector control
    gpu_probe.py      Optional local CUDA test for the 2.7B checkpoint
  tests/
    test_serna.py     Persistence, reset, retry, configuration, and probe guard tests
    test_mmfree.py   Runtime integration and optional CPU tensor tests
    test_split.py    Rule split and restart artifact checks
    test_custom.py   Custom architecture, causality, training gradient, and state restore checks
  .serna/              Generated database and future local artifacts
  models/              Local GPU checkpoints supplied on the home PC
```

| Stage | Included here | Work on the home PC |
| --- | --- | --- |
| Runtime | CLI, toy state, atomic checkpoint and event writes, deterministic scoring | Run the model-free smoke test after copying the source |
| 2.7B bring-up | Local-only GPU probe for model loading, state, activations, and embeddings | Install the CUDA environment, supply weights, and run the probe |
| Model-backed experiment | Local 2.7B backend, disk-backed recall, and paired carry/reset report | Run the recall baseline and measure its performance |
| Controller and learning | Activation/embedding interface, zero-vector control, and evaluation plan | Validate the write path on CUDA and train a controller candidate |

## Architecture

```text
task queue / user event / scheduled tick
                  |
                  v
             local runtime <-------> durable run store
                  |
                  v
           MatMul-Free 2.7B -------- attempts + evidence ---> Jev
                  |  ^                                        |
     observations |  | embeddings + proposed weight edits    | gains and regressions
                  v  |                                        v
          subconscious controller <------------------ scored edit history
```

### Pretrained control with MatMul-Free 2.7B as the conscious core

MatMul-Free uses a gated recurrent token mixer. The checkpoint config has 32 layers, one head, width 2,560, and short convolution disabled. In that configuration, the recurrent tensor payload is about 160 KiB per stream at BF16 precision (`32 × 2,560 × 2` bytes). The tensors summarize past processing and have a shape independent of the number of prior steps. Retention quality is experimental. Start with short sequences within the published configuration and measure what survives longer interruptions. [Paper and recurrent architecture](https://arxiv.org/html/2406.02528), [2.7B configuration](https://huggingface.co/ridger/MMfreeLM-2.7B/blob/77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324/config.json), [Recurrent layer implementation](https://github.com/ridgerchu/matmulfreellm/blob/v0.1.0/mmfreelm/layers/hgrn_bit.py)

Use the PyTorch model’s direct `forward()` call. Carry the returned `past_key_values` to the next call as the recurrent state. Request `output_hidden_states=True` at designated read points. For a write, pass a learned vector as `inputs_embeds` of shape `[batch, sequence, hidden_width]`, advancing the recurrent state through that input. The API accepts either token IDs or embeddings in a given call. A one-vector write adds a processing step, so reserve an equivalent step for the appropriate control. The stock generation helper uses `inputs_embeds` only on the initial generation step, which makes the direct forward path important for ongoing writes. [Model implementation](https://github.com/ridgerchu/matmulfreellm/blob/v0.1.0/mmfreelm/models/hgrn_bit/modeling_hgrn_bit.py)

The checkpoint is published as a base language model. Use simple completion formats first, and score agreed answer strings or candidate-label likelihoods. Keep tokenization and scoring the same across conditions. A learned interface can be valuable even if chat-style instruction following is weak. [Published checkpoint and usage](https://huggingface.co/ridger/MMfreeLM-2.7B/blob/77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324/RADME.md)

### Startup and continuous inference

Serena starts a new session with an empty recurrent state. The user begins a conversation to tell her what she is, why she is here, and what her goals are. That exchange is her startup autobiography. The user can answer follow-up questions and add details over multiple turns. During orientation and later work, the runtime sends the latest turn and carries the recurrent state forward. After a restart, it loads the saved state. Test whether Serena retains her role and active goals across a restart and unrelated work using only that state and subsequent observations.

User input is one event source. An idle tick can also sample a question to investigate or resume an unfinished one. The core can read sources, form a hypothesis, and try to apply what it found. The controller observes the attempt, and the run record links conclusions back to the evidence Jev can check.

### Subconscious controller

The subconscious is intended to be a second model with its own weights and learning history. It observes core activations, actions, and recent results. It decides when to supply a memory as an embedding, adjust a skill's active weights, request more practice, or leave the core to continue. Begin with straightforward queue rules and a narrow experimental read/write interface. Train the second model once there are scored traces and repeatable baselines.

The current interface reads the last position at the end of the distraction. A controller may return one `[1, 1, hidden_width]` embedding or abstain. `--controller off` omits the write. `--controller zero` exercises the same input path with one zero vector so you can measure the effect of inserting a step. The zero vector can change the model’s state and has no trained behavior. A learned controller, persistent controller memory, and queue scheduling are later milestones.

1. **Read.** Sample the last position from one chosen layer at a fixed boundary. Compare a few layer choices on validation data, then fix the selection for the held-out run. A small classifier can test whether the activation carries a goal, progress flag, or uncertainty signal.
2. **Store.** Keep a compact controller representation and, when useful, a pointer to a verified memory entry. Give every experimental condition the same permissions for reading explicit memory. When the question is what recurrence alone retains, disable retrieval for the primary comparison.
3. **Write.** Train a small projection to produce a bounded embedding in the model’s input space. Start with one write at a planned interruption boundary. Match its scale to normal token embeddings and track its effect on unrelated outputs before increasing frequency.
4. **Adapt.** During a learning session, let the controller propose small, reversible edits to designated trainable weights and try them in a candidate branch at a task checkpoint. Log what it saw, the starting weights, the edit, and the result against the same starting condition. Jev scores the change before it can carry forward. Install approved versions at a boundary where recurrent state can be rebuilt for the new weights.

A successful subtask is to recover an earlier goal after a distraction while matching the controller against shuffled signals and an ordinary text reminder. Tracking the controls distinguishes useful information in a learned vector from effects of simply advancing the model by an extra step.

### Jev and verification

Jev starts as deterministic Python. It receives a candidate answer plus the evaluator-owned case key and returns an exact result. The task runner supplies the reference answer only to Jev. Future memory retrieval should access approved experiences, with held-out answers and feedback kept in the evaluation store. The current SQLite event view is for inspection by the operator.

Grow Jev through generated tasks whose answers can be computed independently, such as delayed recall, grid navigation, short arithmetic, and rule execution. The long-term design adds a separate verifier model for open-ended work. For research tasks, check claims against their cited evidence and track unsupported claims and abstentions. For weight edits, compare the starting version and candidate on matched checks for the target skill and previously learned skills. The result should show whether a change improved the intended behavior, degraded other behavior, or left too little evidence to decide. Keep evaluation answers and protected test cases outside the learning episode.

### State and restart semantics

| State | Storage plan | Purpose |
| --- | --- | --- |
| Inference state | Per-layer Safetensors snapshot stored as a SQLite blob | Continue the current stream at the next input |
| Task state | SQLite, with run ID, phase, seed, limits, and progress | Resume the same experimental work after a restart |
| Short-term exact recall | Working recurrent state with a bounded recent-event buffer to test as a fallback | Recall the wording of a recent user turn when needed |
| Conceptual memory | Planned compact concept representations linked to source events | Recall the meaning of an experience and apply it in a new situation |
| Weight-based memory and skills | Versioned memory modules or skill adapters with training and evaluation records | Test what can be remembered or done using learned parameters in a fresh session |
| Controller state | Versioned subconscious model weights and its learning history | Reuse improvements in how the system chooses and evaluates edits |
| Evaluation state | Jev scores and references, with held-out access isolated | Keep the source of each verdict and reproduce comparisons |

Every step commits the checkpoint, next step number, and its event together in SQLite. A failed step leaves the preceding snapshot usable. The backend receives the current observation and an explicit state blob. The GPU backend snapshots the recurrent cache after the cue and distraction. It releases that state after scoring the query so that each episode starts fresh. Work is bounded by a CLI step limit and a per-run episode count.

The runtime binds each GPU run to the backend version, controller setting, and SHA-256 fingerprint of the local weights, model configuration, and tokenizer files. This keeps a resumed run tied to the same inputs even if the checkpoint directory moves. The file check re-reads the weights once per CLI invocation. Snapshots validate the per-layer shape and BF16 dtype before moving back to CUDA. Later versions that change weights, sampling, or controller state should include the corresponding artifact IDs and optional RNG state. After a weight change, start from an episode boundary or replay an approved prefix to build fresh state under the new version. [Safetensors byte API](https://huggingface.co/docs/safetensors/en/api/torch)

### Memory over time

Give recent events a short period of exact recall. If a user asks “Hey, how's the weather?” and immediately asks what they just said, the system should recover the words. If that episode is retained, recalling the next day that the user asked about the weather is enough. Test the recurrent state on its own first, then measure how much a small recent-event buffer helps.

For durable memory, consolidate an experience into a compact representation of what happened, what was learned, and where it applies. Test whether the representation can support answers to paraphrased questions and transfer to related situations. A compact vector or structured record gives a baseline for an experiment that encodes the same experience in a small trainable memory module. For the weight-based condition, clear the temporary state and disable record and vector retrieval before testing whether the new memory is available from the saved parameters alone.

### Specialized capacity and dynamic weight recall

Explore trainable modules for broad reasoning, language, and domain skills alongside a shared core. Treat where to put those modules and how much specialization they achieve as experiments. Start with a fixed total budget for active trainable parameters and let the controller allocate it as task demand shifts. In a mathematics-heavy workload, it could activate fewer fine arts parameters and assign spare trainable capacity to mathematics. Keep the saved arts weights available to restore when the workload changes again. Compare this allocation with a fixed split under the same total budget.

Store approved skill deltas and useful combinations as versioned artifacts tied to the base checkpoint, the modules they affect, and the tasks on which they were verified. On a new task, the controller can recall a compatible set, load it at a task boundary, and adapt a copy during the session. Test each combination before promoting it. Compare skill recall against starting from unadapted weights and measure both how quickly the recalled skill becomes useful and whether earlier skills still work after repeated switches.

## Action plan

### Milestone 0 · Verify the model-free foundation

Run the commands above. Inspect the `observe`, `distract`, and `query` events and verify that the second invocation resumes at the right phase. Confirm the carry and reset results use the same seed and receive the same recall questions. Repeat a completed run and check that the scorecard stays stable. This establishes the harness before it has a learned model.

### Milestone 1 · Bring up the 2.7B checkpoint

Run the GPU probe in the home PC environment described below. It checks that the model loads on CUDA, returns the 32-layer recurrent state, exposes hidden activations, accepts token-equivalent input embeddings alongside a restored cache, and reproduces continuation logits after a Safetensors round trip inside the probe process. Record the JSON, elapsed time, and allocated and reserved VRAM. The probe reports chunked versus full-input logit drift and reset versus carry drift as diagnostics. Its `passed` flag covers saved-state equivalence and token-equivalent embedding input.

The `run` command supports stopping immediately after the cue and resuming in a second invocation. Compare that result with a carry run issued as a single CLI invocation. Both runtime paths checkpoint at each tick. Use the probe’s in-memory versus restored comparison to check logit equivalence. Cold-start timing includes dependency and kernel overhead, so record at least one warm run before estimating steady-state cost.

### Milestone 2 · Measure state retention with the real model

The model-backed recall experiment uses a short observation sequence, a completion-style prompt, and deterministic candidate scoring. It chooses the highest mean log probability per continuation token. The published tokenizer splits some answer words into more tokens than others, so the mean removes the direct penalty from summing a longer sequence. Multi-token continuations start from independent copies of the query state because the upstream cache updates in place. Jev receives the chosen answer and is the only component that compares it with the held-out target. The first two runtime conditions are `carry` and `reset`. Full replay and explicit reminders remain follow-up controls. [Upstream recurrent cache](https://github.com/ridgerchu/matmulfreellm/blob/v0.1.0/mmfreelm/models/utils.py)

| Condition | Intervention | What it measures |
| --- | --- | --- |
| Full replay | Re-encode the prefix, distraction, and query together | Reference result with the input available for reconstruction |
| Carried state | Supply new input chunks alongside the running cache | Effect of normal recurrent continuation |
| Restored state | Save at the interruption, restart, restore, and continue | Effect of the durability boundary |
| Reset state | Clear the state at the same interruption | Task behavior without the earlier observation |
| Explicit reminder | Provide a short cue through the ordinary text path | Benefit and compute cost of explicit memory access |

Start with arbitrary code words and four answer candidates. Then add a rule task with an unfinished goal, such as following a small grid route after an unrelated interruption. Use multiple seeds, randomize target label position, vary the delay, and score matched cases across conditions. Start with 100 held-out episodes per condition for a pilot. Inspect accuracy, aborts, per-delay scores, and paired differences. Change the test family if the base model sits near a floor or ceiling across controls.

### Milestone 3 · Test the nonverbal channel

Freeze the 2.7B core. Use a compact reader and a single-vector writer. Validate with matched episodes and identical task text. Compare no write, a neutral extra step, a shuffled vector from a different episode, a learned vector, and a text reminder. Use cue assignments and task combinations reserved for testing. Record vector norms, write position, recovery success, GPU time, and unrelated-task accuracy. A pilot win is a repeatable gain over matched controls and a transparent comparison with the explicit text baseline.

### Milestone 4 · Introduce bounded curiosity

Let the runtime select short tasks from a local queue with family, estimated cost, last result, and eligible next actions. Begin with a fixed rule that favors a mix of partly solved and under-sampled tasks. Put backoff on repeated failures and cap picks per family so that easy tasks or impossible ones cannot dominate. Each unattended session has a step or time budget and saves checkpoints as it goes. Start with a foreground command you can interrupt.

Compare the informed queue with a random queue using matched starting state and equal wall-clock GPU budgets. Count verified gains on fresh validation cases per GPU second, alongside task diversity and actual GPU time. Track validation by fixed window so the controller cannot increase its score by selecting an easier evaluation. The first objective is better practice allocation. Then add research episodes initiated by a user goal or a question generated during an idle period. Give each episode a source and time budget, and log which sources, experiments, and controller interventions led to a verified result.

### Milestone 5 · Sleep, adaptation, and consolidation

1. **Awake.** Advance the queue and collect scored attempts. Record the controller's observations, its memory and weight interventions, the before-and-after artifact versions, and Jev's evidence for each result.
2. **Trigger.** After a minimum number of verified edits, trigger sleep when the rolling improvement per GPU second from recent edits stays below a preset threshold. Use a fixed validation set, a minimum sample count, and a cooldown.
3. **Sleep.** Replay helpful and harmful edits from recent and older episodes. Train a versioned subconscious candidate on Jev's paired outcomes. The reward should favor transfer to new cases and penalize regressions, unsupported claims, and compute cost. Start by learning to rank candidate edits from the logged outcomes, then test reinforcement learning when the scores are repeatable. Explore a reversible adapter for the core after a custom-layer train, save, reload, and disable test succeeds. Standard LoRA support for ordinary linear layers leaves compatibility with this checkpoint’s custom `BitLinear` and `FusedBitLinear` paths to be measured.
4. **Verify.** Give the active and candidate subconscious models the same starting core weights, fresh learning tasks, and matched compute budgets. Let each try its own edits, then use Jev to score the resulting core versions on unseen cases and a retention suite. Keep a locked test set for milestone reporting. A starting pilot rule can require a five-percentage-point validation gain, a paired 95% confidence interval on that gain above zero, and a retention drop no larger than two points.
5. **Awaken.** Publish an approved version by changing the active artifact reference at an episode boundary. Keep the last accepted version available for rollback. Preserve the base checkpoint and versioned controller or adapter artifacts so that a rejected trial is reproducible.

Repeat the awake and sleep cycle across task families. The aim is for each verified update to the subconscious to improve the next round of core adaptation. Compare repeated cycles with a frozen controller and with an ordinary adapter-training baseline given the same evidence, examples, and compute.

Training a small controller on collected features is the first adaptation target. Training through a frozen core to learn embedding writes still requires gradients through the model’s forward computation. Measure its VRAM before selecting sequence length or batch size. Keep training and inference on the GPU one at a time for the initial build.

### Milestone 6 · Verify learning in a fresh session

1. **Establish the baseline.** Give the system a new task with independently checkable answers. Start with a generated rule system whose rules vary by seed. Give the learner a source packet and practice problems. Reserve different examples, combinations, and phrasings for evaluation, and measure performance before adaptation.
2. **Run the learning episode.** Let the core research the task, explain what it found, and practice. The subconscious monitors it, can supply learned information as embeddings, and proposes edits to the designated weights. Jev scores the results and records which edits earned approval.
3. **Restart and isolate what transferred.** Open a fresh process using the same base checkpoint. Evaluate the starting weights, the saved core edits, and the saved memory module in separate runs under the same conditions. Give each run only the current test input. Disable recurrent and controller state restore, old transcripts, source access, external memory retrieval, controller hints, and automatic skill loading. Run additional arms for ordinary text retrieval, conceptual memory retrieval, and recalled skill weights to measure how much each contributes.
4. **Measure transfer and retention.** Score factual accuracy, application of the new skill to unfamiliar cases, and performance on earlier skills. Repeat after unrelated learning episodes and after reloading a previously saved skill. A successful weights-only result improves held-out performance after restart, across multiple seeds, with acceptable retention on older tasks. A successful recursive loop improves how reliably or efficiently the subconscious produces those gains in later episodes.

## Evaluation and run records

For each experiment record the checkpoint revision, dependency versions, GPU and VRAM, seed, task family and split versions, intervention, model state and memory access policy, decision or adapter version, and token or step budget. Measure exact-match or task-success rate, invalid outputs, accuracy by delay, wall-clock and GPU time, and peak allocated and reserved memory. Use task seeds assigned to development, validation, and locked test; the same case should be shared across conditions for paired analysis. Record failures by category so a kernel crash, invalid answer, and verified wrong answer can be distinguished.

Interpretation depends on where an improvement persists. A gain that disappears after clearing session state belongs to state retention. A gain that needs explicit retrieval belongs to memory access. A gain that survives reload with retrieval off is evidence for the trained weights under that test. A more efficient scheduler should beat random practice across repeated equal-budget runs.

## Home PC setup

### Machine and operating system

The target is your RTX 3060 with 12 GB VRAM and 32 GB of system RAM. The published BF16 weights occupy about 5.4 GB on disk. The runtime also needs space for the CUDA context, temporary tensors, and the allocator cache. The recurrent cache alone is small. Reserve at least 20 GB of free disk space as a starting allowance for weights, the Python environment, and local artifacts. Keep the benchmark batch size at one for first bring-up. [Checkpoint files](https://huggingface.co/ridger/MMfreeLM-2.7B/tree/77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324)

- On Windows, use WSL 2 with Ubuntu for the first GPU attempt and a current NVIDIA Windows driver with WSL support. Run the commands from inside Ubuntu after `nvidia-smi` can see the card. Keeping the project in the WSL filesystem is a practical starting point for file I/O. [Microsoft CUDA on WSL guide](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl), [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- On native Linux, use the Linux NVIDIA driver and check for the card with `nvidia-smi` before installing Python dependencies. A working CUDA build of PyTorch is the next check. [PyTorch install documentation](https://pytorch.org/get-started/locally/)
- Copy the source and tests to the PC. Recreate the Python environment there. You can copy `.serna/runs.sqlite3` if you want to inspect prior model-free runs on the PC. Use ordinary project or file transfer and keep the model weights in their own directory.

### Install a candidate CUDA environment

Start with Python 3.11 available as `python3.11`, Git, and a C toolchain for Triton’s build steps. The following pins are a compatibility starting point from the CUDA 12.1 wheel, the upstream Triton requirement, and the Transformers version in the published checkpoint configuration. They are **unverified on the 3060**. Keep them in a separate GPU environment and record the actual working versions after the first successful probe. [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/#v222), [MatMul-Free runtime release](https://github.com/ridgerchu/matmulfreellm/tree/v0.1.0), [Checkpoint configuration](https://huggingface.co/ridger/MMfreeLM-2.7B/blob/77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324/config.json)

```sh
nvidia-smi
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging
python -m pip install 'numpy<2'
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install transformers==4.40.2 einops ninja sentencepiece safetensors
python -m pip install --no-build-isolation --no-deps 'git+https://github.com/ridgerchu/matmulfreellm.git@557d4f72df4988e2f7cbe30aed90f04ba5496715'
python -m pip check
python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
python -c "from mmfreelm.models import HGRNBitForCausalLM; print(HGRNBitForCausalLM.__name__)"
```

### Supply weights and run the probe

If you already have the model snapshot, point `--checkpoint` at its directory. When you choose to download it on the PC, this command explicitly fetches the pinned revision into `models/mmfreelm-2.7b`. The environment setup above and the repository’s CLI contain no automatic model download.

```sh
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ridger/MMfreeLM-2.7B",
    revision="77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324",
    local_dir="models/mmfreelm-2.7b",
)
PY

HF_HUB_OFFLINE=1 python -m serna probe --checkpoint models/mmfreelm-2.7b
```

The probe uses the locally installed upstream model implementation and local Safetensors weights. Its recurrent snapshot is held in memory for the round trip. Save stdout to a run report when you want to keep the measurements. [Hugging Face snapshot download documentation](https://huggingface.co/docs/huggingface_hub/guides/download)

### Run the 2.7B recall experiment

After the probe passes, run one step to checkpoint the cue, then start a second process to finish the run. The reset arm uses the same seed and episode count. Keep the checkpoint directory and controller option the same on both arms. The example verifies three cases and is sized for first bring-up.

```sh
export HF_HUB_OFFLINE=1
python -m serna run --checkpoint models/mmfreelm-2.7b --run-id gpu-carry --episodes 3 --seed 7 --steps 1
python -m serna run --checkpoint models/mmfreelm-2.7b --run-id gpu-carry
python -m serna run --checkpoint models/mmfreelm-2.7b --run-id gpu-reset --episodes 3 --seed 7 --condition reset
python -m serna compare gpu-carry gpu-reset
python -m serna status --run-id gpu-carry --events
```

`compare` reports accuracy difference and counts of cases that succeeded in both, just one, or neither condition. Jev scores the selected answer. The real model’s accuracy is an experiment. For a separate test of the nonverbal write path, create a new run ID and add `--controller zero` to the `run` command. If you stop early, use the same controller option on resume.

| Symptom | First check |
| --- | --- |
| `nvidia-smi` fails | Check the host NVIDIA driver and GPU visibility from inside Linux or WSL |
| `torch.cuda.is_available()` is false | Check the installed wheel’s `torch.version.cuda` and ensure the probe uses the same environment |
| Triton or Transformers import error | Capture exact dependency versions and trace the failing import against the pinned upstream code |
| Checkpoint rejected | Confirm the path contains the 2.7B `config.json`, tokenizer files, Safetensors index, and both shards |
| Out of memory | Close GPU-heavy apps and rerun the short single-stream probe. Capture the first failing operation and process VRAM before changing the model format |
| Restore and carry differ | Verify tensor shape, dtype, ordering, and the number of consumed tokens. Compare identical suffixes and measure numerical drift before running semantic tests |

## First home PC session checklist

1. Copy the source and run the model-free tests.
2. Reproduce the carry and reset scorecards in separate processes.
3. Check CUDA visibility and save the Python, Torch, Triton, and driver versions.
4. When ready, supply the pinned local checkpoint and run the probe twice. Record the report from each run.
5. Run the carry and reset commands above, including the carry restart after the cue. Keep the paired report as the initial recall baseline before starting controller training.
