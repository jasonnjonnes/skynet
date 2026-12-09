# skynet

Skynet is a local research prototype for continuous, stateful processing around **MatMul-Free LM 2.7B**. The central experiment is whether a recurrent language model can retain an active goal across interruptions and benefit from a small controller that reads and writes internal representations. A separate evaluator named **Jev** measures the result. Later experiments test whether the system can choose productive practice and retain improvements through controlled training.

The project includes a model-free experiment, a local CUDA probe, and a 2.7B backend that runs the same recall experiment with real recurrent state. The probe and backend expect a local copy of the 2.7B checkpoint. The model weights are outside this project.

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

## Goals and evidence

| Question | Measurement | First credible result |
| --- | --- | --- |
| Can the 2.7B core continue after a restart? | Compare an in-memory pause with a disk save and fresh-process restore on the same suffix | Restored behavior matches in-memory behavior within a documented tolerance |
| How much useful context survives recurrence? | Compare intact state with reset state at several distraction lengths | Carry improves held-out recall and goal completion at measurable delays |
| Can a nonverbal controller help recover a goal? | Compare learned vectors with no signal, shuffled signals, and a text reminder | A learned signal improves held-out scores relative to matched controls |
| Can curiosity spend compute better? | Compare targeted practice with randomized practice under equal budgets | Targeted practice yields more verified improvement per GPU second |
| Can training make the improvement durable? | Score a reloaded checkpoint on fresh tasks with retrieval disabled | A gain persists across restarts and clears a regression check |

In this project, continuous processing means a process that can advance its own work and resume an ongoing recurrent stream. An idle process waits for its next event or scheduled tick. Nonverbal communication means exchanging numeric representations through a defined model interface. Conscious and subconscious are names for components in the design. The experiments measure observable behavior, and the question of subjective experience remains open.

## Project structure

```text
skynet/
  README.md             Blueprint, experiment protocol, and home PC runbook
  serna/
    __main__.py        run, status, compare, and probe commands
    experiment.py     Backend interface, toy backend, recall task, and Jev scorer
    runtime.py        Bounded stepping, durable checkpoint, and SQLite event log
    mmfree.py         Local 2.7B core, recurrent backend, and candidate scoring
    controller.py     Activation-to-embedding interface and zero-vector control
    gpu_probe.py      Optional local CUDA test for the 2.7B checkpoint
  tests/
    test_serna.py     Persistence, reset, retry, configuration, and probe guard tests
    test_mmfree.py   Runtime integration and optional CPU tensor tests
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
           MatMul-Free 2.7B -------> candidate answer -------> Jev
                  |  ^                                        |
  activation read |  | embedding signal                       | score + evidence
                  v  |                                        v
          subconscious controller <------------------ verified experience
```

### MatMul-Free 2.7B as the conscious core

MatMul-Free uses a gated recurrent token mixer. The checkpoint config has 32 layers, one head, width 2,560, and short convolution disabled. In that configuration, the recurrent tensor payload is about 160 KiB per stream at BF16 precision (`32 × 2,560 × 2` bytes). The tensors summarize past processing and have a shape independent of the number of prior steps. Retention quality is experimental. Start with short sequences within the published configuration and measure what survives longer interruptions. [Paper and recurrent architecture](https://arxiv.org/html/2406.02528), [2.7B configuration](https://huggingface.co/ridger/MMfreeLM-2.7B/blob/77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324/config.json), [Recurrent layer implementation](https://github.com/ridgerchu/matmulfreellm/blob/v0.1.0/mmfreelm/layers/hgrn_bit.py)

Use the PyTorch model’s direct `forward()` call. Carry the returned `past_key_values` to the next call as the recurrent state. Request `output_hidden_states=True` at designated read points. For a write, pass a learned vector as `inputs_embeds` of shape `[batch, sequence, hidden_width]`, advancing the recurrent state through that input. The API accepts either token IDs or embeddings in a given call. A one-vector write adds a processing step, so reserve an equivalent step for the appropriate control. The stock generation helper uses `inputs_embeds` only on the initial generation step, which makes the direct forward path important for ongoing writes. [Model implementation](https://github.com/ridgerchu/matmulfreellm/blob/v0.1.0/mmfreelm/models/hgrn_bit/modeling_hgrn_bit.py)

The checkpoint is published as a base language model. Use simple completion formats first, and score agreed answer strings or candidate-label likelihoods. Keep tokenization and scoring the same across conditions. A learned interface can be valuable even if chat-style instruction following is weak. [Published checkpoint and usage](https://huggingface.co/ridger/MMfreeLM-2.7B/blob/77deff0c1c9ac79aa51eb3ab7dd34fc375bf9324/RADME.md)

### Subconscious controller

The controller has three responsibilities. It reads compact features from the core, helps route work using recent results, and proposes what to retain or train. Begin with straightforward queue rules and a narrow experimental read/write interface. A small learned module can be added once the experiment has scored traces and repeatable baselines.

The current interface reads the last position at the end of the distraction. A controller may return one `[1, 1, hidden_width]` embedding or abstain. `--controller off` omits the write. `--controller zero` exercises the same input path with one zero vector so you can measure the effect of inserting a step. The zero vector can change the model’s state and has no trained behavior. A learned controller, persistent controller memory, and queue scheduling are later milestones.

1. **Read.** Sample the last position from one chosen layer at a fixed boundary. Compare a few layer choices on validation data, then fix the selection for the held-out run. A small classifier can test whether the activation carries a goal, progress flag, or uncertainty signal.
2. **Store.** Keep a compact controller representation and, when useful, a pointer to a verified memory entry. Give every experimental condition the same permissions for reading explicit memory. When the question is what recurrence alone retains, disable retrieval for the primary comparison.
3. **Write.** Train a small projection to produce a bounded embedding in the model’s input space. Start with one write at a planned interruption boundary. Match its scale to normal token embeddings and track its effect on unrelated outputs before increasing frequency.
4. **Act.** Use the controller’s decisions to prioritize local tasks, schedule an evaluation, or propose a training candidate. Apply any changes to the active configuration through the runtime and Jev’s evaluation gate.

A successful subtask is to recover an earlier goal after a distraction while matching the controller against shuffled signals and an ordinary text reminder. Tracking the controls distinguishes useful information in a learned vector from effects of simply advancing the model by an extra step.

### Jev and verification

Jev starts as deterministic Python. It receives a candidate answer plus the evaluator-owned case key and returns an exact result. The task runner supplies the reference answer only to Jev. Future memory retrieval should access approved experiences, with held-out answers and feedback kept in the evaluation store. The current SQLite event view is for inspection by the operator.

Grow Jev through generated tasks whose answers can be computed independently, such as delayed recall, grid navigation, short arithmetic, and rule execution. Report invalid responses and abstentions explicitly. For later open-ended tasks, a local or external judge can provide a separate qualitative score alongside outcomes that can be checked directly. The initial build requires no judge API.

### State and restart semantics

| State | Storage plan | Purpose |
| --- | --- | --- |
| Inference state | Per-layer Safetensors snapshot stored as a SQLite blob | Continue the current stream at the next input |
| Task state | SQLite, with run ID, phase, seed, limits, and progress | Resume the same experimental work after a restart |
| Explicit memory | Planned SQLite tables for verified items and provenance | Recover selected experiences across tasks and runs |
| Learned state | Versioned controller or adapter weights and evaluation metadata | Reuse improvements through future sessions |
| Evaluation state | Jev scores and references, with held-out access isolated | Keep the source of each verdict and reproduce comparisons |

Every step commits the checkpoint, next step number, and its event together in SQLite. A failed step leaves the preceding snapshot usable. The backend receives the current observation and an explicit state blob. The GPU backend snapshots the recurrent cache after the cue and distraction. It releases that state after scoring the query so that each episode starts fresh. Work is bounded by a CLI step limit and a per-run episode count.

The runtime binds each GPU run to the backend version, controller setting, and SHA-256 fingerprint of the local weights, model configuration, and tokenizer files. This keeps a resumed run tied to the same inputs even if the checkpoint directory moves. The file check re-reads the weights once per CLI invocation. Snapshots validate the per-layer shape and BF16 dtype before moving back to CUDA. Later versions that change weights, sampling, or controller state should include the corresponding artifact IDs and optional RNG state. After a weight change, start from an episode boundary or replay an approved prefix to build fresh state under the new version. [Safetensors byte API](https://huggingface.co/docs/safetensors/en/api/torch)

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

Compare the informed queue with a random queue using matched starting state and equal wall-clock GPU budgets. Count verified gains on fresh validation cases per GPU second, alongside task diversity and actual GPU time. Track validation by fixed window so the controller cannot increase its score by selecting an easier evaluation. The first objective is better practice allocation. More open-ended question generation can follow once the queue’s reward signal is trustworthy.

### Milestone 5 · Sleep, adaptation, and consolidation

1. **Awake.** Advance the queue and collect scored attempts. Record which active state, controller version, and memory items contributed to each result.
2. **Trigger.** Start with a minimum batch of verified examples. After logging enough cycles, evaluate a fatigue trigger based on the rolling change in validation accuracy divided by GPU seconds. Use a minimum sample count, a cooldown, and a fixed evaluation set for the comparison.
3. **Sleep.** Replay a mix of recent and older examples. Train a versioned candidate controller first. Explore a reversible adapter for the core only after a custom-layer train, save, reload, and disable test succeeds. Standard LoRA support for ordinary linear layers leaves compatibility with this checkpoint’s custom `BitLinear` and `FusedBitLinear` paths to be measured.
4. **Verify.** Compare the active and candidate versions on identical validation cases, a separate retention suite, and a compute budget. Keep a locked test set for milestone reporting. Write down the gain and regression thresholds before evaluating a candidate. A starting pilot rule can require a five-percentage-point validation gain, a paired 95% confidence interval on that gain above zero, and a retention drop no larger than two points.
5. **Awaken.** Publish an approved version by changing the active artifact reference at an episode boundary. Keep the last accepted version available for rollback. Preserve the base checkpoint and versioned controller or adapter artifacts so that a rejected trial is reproducible.

Training a small controller on collected features is the first adaptation target. Training through a frozen core to learn embedding writes still requires gradients through the model’s forward computation. Measure its VRAM before selecting sequence length or batch size. Keep training and inference on the GPU one at a time for the initial build.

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
