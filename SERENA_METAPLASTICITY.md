# Can Serena revise an old rule and keep the correction?

**Yes, in a controlled simulation.** After a rule changed and the session reset again, the new writer predicted the changed output correctly 66.48% of the time. The previous hybrid given the same practice scored 21.85%. Most of the improvement came from changes in how the writer responds to evidence during a lesson. Saving its learning history between lessons added little. General improvement in learning efficiency across domains remains unproven.

The active [regional base](SERENA_BASE.md) is `serena-meta-base-20261212` with identity `9e8da6451d5c1761db725792511ed4f21f69cb6f118fb35c07363f92740c9f73`. The parent `serena-plasticity-base-20261212` remains available for exact comparisons. The saved base includes the practiced writer. The GPU validation lessons ran on a disposable copy.

## What changed

[MetaWriter](serna/metaplastic.py) keeps the [previous hybrid's](SERENA_HYBRID_COMPARISON.md) 5,548 controller parameters and adds 3,461 parameters. It predicts how to apply local rules using the recent state of each output and four overlapping learned groups. The local equations, bounds, time constants, practice schedule and losses are engineering choices. The network cannot emit an arbitrary weight vector.

* **Error sensitivity.** Immediate disagreement, repeated conflict, reliability and signed feedback influence the learning rate. A single unreliable reading carries less pressure to reopen a protected connection than a sustained conflict.
* **Activity threshold.** With binary teaching signals, the old `abs(y) − θ` factor could never become negative. The new term `x p (abs(p) − θ)` uses the graded local prediction `p = tanh(Wx)`. Its contribution can strengthen or weaken a connection. The threshold tracks recent and longer-term activity.
* **Stability and forgetting.** Protection builds on consistent local associations. Learned gates can release protection, shorten an old trace, selectively weaken opposing connections and change how quickly a new association reaches slow weights.
* **Multiple time scales.** Short and intermediate conflict, error, agreement, energy, stability and signed feedback evolve at different rates. A learned persistence network controls how much survives a reset. A new session starts with slow weights, a threshold, decayed summaries and protection. The previous fast residual, recurrent controller state, immediate conflict, eligibility trace, evidence and count are cleared.
* **Sleep.** Later performance trains the writer by backpropagating through its own earlier local updates and a reset. Live updates require no backpropagation. The shared world sleep loop adds a writer-only step on six independent practice trajectories. Speech sleep uses later tokens after an in-document reset. The neural confidence verifier still advises the writer without vetoing edits.

Saved training profiles are separate for speech (six regions), simulated observations and the native predictor. Actual committed lessons update them. Scoring, rejected lessons and speculative replay do not publish history. Studio keeps its chat-specific state in SQLite. A new chat within a generation receives consolidated speech weights and the compressed profile. It receives no transcript as a prompt.

The migration checks the parent, initial writer and practiced tensor hashes. It retains the old strategy prefix in delayed replay and initializes the extra coordinates at zero. The new writer starts with fresh optimizer moments. Other optimizer state, the 908 world entries, four prior world-sleep cycles and review queues survive. The new profile buffers start empty so the practice and validation worlds cannot become stored personal history.

## Equal-practice comparison

Both writers started with the exact same trained hybrid controller. Each got 64 extra AdamW updates at 0.0025, six initial worlds per step, identical readings and identical practice losses. The new writer took 11.2 CPU seconds versus 6.4 for the control during the first fit. This matches exposures and optimizer steps. The new writer has more parameters and uses more compute.

Each [practice trajectory](serna/meta_study.py) has 16 readings followed by a reset. Three branches then train correction of one changed rule, resistance to one misleading reading, and learning new wiring from the same family with the earlier fast and slow matrices cleared. The objective weights initial learning at 28%, initial slow recall at 12%, later learning at 48% and later slow recall at 12%. The grader emphasizes the changed output. The writer receives observations and feedback derived from its own pre-write forecasts. It never receives the grader's change mask, family, future answers or test scores.

Both checkpoints were saved before generating the exam. The isolated exam used 12 seeds, four families and six worlds per family per seed, with a disjoint input pool. The selector family was excluded from this practice schedule. Each world used 32 held-out queries. Initial exact accuracy requires all 12 outputs correct and averages the scores after 4, 8, 12 and 16 observations. After the reset, one of three active rules reverses. The next eight readings use distinct inputs. The correction and preservation columns score individual active outputs. The final two columns grade the slow weights after discarding the fast edits.

| Writer | Initial exact | Changed rule | Two preserved rules | Changed rule after reset | All 12 after reset |
|---|---:|---:|---:|---:|---:|
| Parent as saved | 41.47% | 38.78% | 83.61% | 21.90% | 12.27% |
| Parent with equal practice | 43.48% | 63.87% | 80.14% | 21.85% | 11.73% |
| New rules before extra practice | 40.31% | 58.32% | 83.30% | 49.02% | 38.73% |
| **New writer after practice** | **45.54%** | **70.11%** | **85.05%** | **66.48%** | **54.29%** |
| New writer, history cleared each reset | 45.54% | 70.11% | 84.93% | 66.40% | 54.28% |
| New writer, controller outputs fixed to practice means | 45.05% | 66.84% | 85.15% | 62.15% | 50.48% |

The new writer beat the equally practiced parent on the changed output after reset on all 12 exam seeds. Holding neural controls at their practice means still preserves the local activity-dependent equations. Adaptive controls added 4.33 percentage points over this control. The substantial remaining gain includes the new equations and the learned average settings. On a repeat fit with different initial adaptation weights and practice seeds, the same exam gave 66.35% versus 22.84% after reset. The repeat reused exam worlds and did not replace the first checkpoint.

**Limits.** After one misleading reading and seven valid ones, the new writer scored 81.76% on that output, down from 85.04% before the misleading reading. The equally practiced parent scored 69.26% at the end. On a real reversal, starting with empty matrices still scored 73.89% versus 70.11% with prior knowledge. On independently rewired tasks, keeping only the learning profile scored 39.84% exact after eight readings versus 40.04% from a cold start. Persistent history measurably changes writes, but those changes have yet to show a reliable transfer benefit.


## Eight separate sessions

A [second panel](serna/meta_sessions.py) used 288 different worlds with paired conditions. Every session exposed four new readings, consolidated, cleared transient state and then scored the same 24 hidden queries. One condition kept all rules stable. In the other, the same output reversed in sessions 3, 5 and 7. Scores below are exact after session 8. The fourth column isolates the output that changed.

| Writer | Stable environment | Changing environment | Changed output |
|---|---:|---:|---:|
| Parent with equal practice | 39.0% | 24.5% | 50.2% |
| New writer | 41.0% | 27.3% | 53.6% |
| New writer with history cleared | 40.8% | 27.3% | 53.4% |
| Fixed mean controls | 40.7% | 25.8% | 51.1% |

The new writer scored 52.5%, 56.6% and 53.6% on the changing output at the end of each two-session reversal. These scores do not show progressively faster learning. The short four-reading sessions make this test harder than the single-reversal experiment.

## Full model on the GPU

[The integration check](serna/meta_check.py) reopened the saved generation and substituted complete writer modules in the same 2.75B regional model. The 96 previously used comparison worlds had 32 queries each at four budgets. The writer was frozen during scoring and each arm started with an empty skill bank. The first pass allowed the existing feature-composition method. The second blocked it. The original pre-hybrid writer and archived mixture were blocked throughout this check.

| Writer | Mean exact | Exact after 16 readings | Mean without composition |
|---|---:|---:|---:|
| Parent as saved | 44.48% | 69.24% | 42.90% |
| Parent with equal practice | 46.92% | 72.01% | 44.92% |
| New writer | 48.40% | 73.31% | 46.83% |

Unassisted language stayed at 502 of 1,024 next-token targets with mean negative log likelihood 2.368147. The model stayed silent on the introduction. The original world prediction masks changed, as expected after replacing the writer. In a separate investigation Serena chose 16 readings. With skill retrieval disconnected, native prediction rose from 0 to 1 of 64 exact cases and from 590 to 610 of 768 correct bits. This is weak evidence for learning directly in the core.

On the disposable copy, a delayed teacher correction changed 256 core weights. Speech sleep used nine later targets after a reset and changed 8,746 writer parameters. World sleep changed 9,008 writer parameters and edited 631 weights across all six regions. The three profiles updated. Fresh chat restored 576 protected connections and 336 nonzero slower statistics. The largest difference in the next proposed write with versus without history was 0.016. These counts verify the paths were active. They say nothing about fluency or the quality of each change.

## Reproduction

From WSL in the repository, use fresh output locations. The final check leaves the active generation alone unless explicitly passed `--activate`.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
parent="$store/serena-plasticity-base-20261212"
study="$store/serena-meta-reproduction"
python -m serna.meta_study --base "$parent" --output "$study"
python -m serna.meta_sessions "$study"
python -m serna.meta_study --base "$parent" --output "$study-repeat" \
    --seed 52011017 --controller-seed 732
python -m serna.base metaplastic --path "$parent" --seed 731 \
    --practice "$study" --output "$study-base"
python -m serna.meta_check --base "$study-base" --study "$study" --output "$study-check.json"
```

The local study directory is `D:\Skynet-Training\serena-meta-study-20261212`. It holds the initial and trained weights, hashes, training curves, `results.json` and `sessions.json`. The repeat is in the adjacent directory ending in `-repeat`. The GPU results are in `D:\Skynet-Training\serena-meta-check-20261212.json`.
