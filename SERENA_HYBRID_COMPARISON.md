# Serena's independent hybrid writer

This study covers the [previous hybrid writer](serna/hybrid_writer.py). The [active generation](SERENA_METAPLASTICITY.md) extends its 5,548-parameter controller. The earlier [archived mixture](SERENA_HYBRID_ARCHIVE.md) included the original neural proposal, which dominated the updates. Its scores describe a different experiment.

## What controls a connection

Each input-to-output connection receives a signed input `x`, a local prediction `p = tanh(Wx)` and an observed response `y`. In a world, the observed response is a signed change in a sensor. In speech, it comes from the residual of the actual next token in the regional representation. The equations use signed activations. They are engineering approximations inspired by research. No single experimentally established algorithm describes all human learning.

| Local effect | Direction before scaling |
|---|---|
| Hebbian association | `x y` |
| Anti-Hebbian weakening of a competing response | `−x p abs(y − p) / 2` |
| Correction from local prediction error | `x (y − p) / 2` |
| Activity-dependent potentiation or depression | `x y (abs(y) − θ)` |

The recurrent controller shares information across four overlapping output groups. Four nonnegative coefficients sum to one. A fixed control sets all four to 0.25 and uses constant rates for every other gate. The only unconstrained signed prediction head estimates future benefit for the verifier and practice loss. It cannot emit a connection update.

* **Activity and stability.** The threshold θ tracks squared predicted activity. The first term also subtracts `y² W` with the same coefficient. Persistent excess activity reduces weight magnitude. Local coactivity competes for a finite learning budget across incoming connections. The controller learns rates, competition strength and how quickly repeated evidence protects a connection. [BCM and Oja models](https://pmc.ncbi.nlm.nih.gov/articles/PMC5247595/) and [homeostatic synaptic scaling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3249629/) motivate these terms.
* **Delayed credit.** An eligibility trace integrates local coactivity over time. A signed outcome signal acts on a saved trace from the prediction. The change scales with learned sensitivity and decreases with protection. Zero eligibility or zero credit produces zero feedback change. This follows the [three-factor learning framework](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2018.00053/full).
* **Durable storage.** Each tagged connection captures a fraction of its fast-to-slow difference. The fraction is `1 − exp(−2 abs(trace) priority (1 − protection))`. Priority combines a learned capture rate and local consistency. An untagged connection cannot consolidate through this path. The inspiration comes from [synaptic tagging and capture](https://pubmed.ncbi.nlm.nih.gov/9020359/). The exact kinetics, thresholds, bounds and constants are design choices.

The writer shares state formats and the reader interface with the old implementation. It loads no old writer parameters, recurrent history or optimizer moments. The integrated model keeps its regional backbone, confidence verifier, inquiry and memory systems. Past observations, their fast and slow memory snapshots, and practice scores remain available. Archived predictions cannot supply the new native predictor's teaching targets. The existing predictor's sensitivity policy and regional edit limits can still scale proposals. Sleep uses backpropagation through the local rules to teach their controller. Live writes need no gradient through the core.

## Isolated comparison

[The CPU experiment](serna/hybrid_comparison.py) starts both new and original writers from random parameters, separately for each run. Both see 20 sleep steps on the same 180 practice worlds. Each gets a fresh set of zeroed local matrices for every exam. Four families include switches, parity, conjunctions and selectors. The selector family is excluded from the additional practice. The public feature basis includes individual inputs and pair products. No world identifiers, wiring, retrieval, regional core or skill composition are available. The original lacks the separate signed feedback input. The trained historical arms include previous practice, so they provide context only.

Each run covers 144 worlds. All 12 output bits must match. The 32 hidden queries per world recur after 4, 8, 12 and 16 readings. Each mean pools 18,432 correlated scores. Run A repeats the earlier pilot B test conditions and supplies the parent writer. Run B changes the initialization and world seeds. Test outcomes do not enter the training loop.

| Writer | A mean exact | B mean exact |
|---|---:|---:|
| Copy the input | 19.94% | 20.20% |
| One gradient step per observation on the local matrix | 19.31% | 19.62% |
| Original initialized from scratch, before → after | 6.18 → 18.12% | 11.81 → 17.23% |
| Local equations with fixed modulation | 41.54% | 41.55% |
| Independent hybrid, before → after | 41.25 → 42.41% | 41.89 → 43.00% |
| Historical original after additional practice | 47.20% | 47.85% |
| Archived mixture after additional practice | 47.18% | 47.86% |

The local equations account for most of the initial advantage. Training the controller beat the fixed setting in all 12 paired seed groups by an average of 0.87 and 1.45 percentage points in runs A and B respectively. The short budget favors a strong starting rule. These tests do not compare full language training or demonstrate recursive self-improvement.

**Revising knowledge remains a weakness.** The test resets the session to slow weights alone, then changes one of three active outputs. After eight further observations the hybrid scored 38.26% and 37.89% on the reversed output. Starting from empty matrices on the same eight observations scored about 72% and 71%. The trained historical original scored 79.75% and 78.78% with its prior memory. Strong persistence can impede correction.

## Full regional check

[The GPU check](serna/hybrid_check.py) reopened generation `88dffeb3d169` and swapped complete writer modules while keeping the 2.75B regional core fixed. It blocks construction and execution of both historical writers during hybrid runs. Each arm faces the same 96 simulated worlds and 32 queries per world, repeated at four observation budgets. A fresh skill bank excludes recall. The second pass also blocks the separate programmed method that fits combinations of features to observed examples.

| Writer | Composition enabled | Composition disabled |
|---|---:|---:|
| Fresh original after 20 steps | 21.29% | 19.10% |
| Fixed local equations | 43.62% | 42.10% |
| Independent hybrid before 20 steps | 43.17% | 41.61% |
| Independent hybrid after 20 steps | **44.48%** | **42.90%** |
| Historically trained original plus 20 steps | 50.46% | 48.55% |
| Archived mixture plus 20 steps | 50.33% | 48.36% |

The hybrid gained 161 exact answers after practice and 106 over fixed modulation out of 12,288 scores with composition enabled. The same comparisons without composition yielded 158 and 98 additional correct answers. The individual core and auxiliary networks still have their original training. These are fresh writer comparisons on one existing model.

The live exercise also blocked backward passes, gradient requests and linear solves. Chat transferred 576 slow values to a fresh session and remained silent on the introduction. A delayed correction edited 256 projection weights. On a separate new rule, the native predictor with recall disconnected went from 590 to 596 correct bits out of 768. **Exact answers stayed at 0/64.** The unassisted language panel reproduced 502/1,024 next tokens and loss 2.368147. The historical world answer masks changed.

During subsequent sleep, speech changed 5,467 controller parameters and world practice changed all 5,548. The regional edit touched only 190 weights across all six regions. Its small reach warrants further study. The exercise ran in memory and did not save its interventions. The selected generation retains four completed world cycles and 908 world memory and skill entries. See `D:/Skynet-Training/serena-plasticity-base-20261212-check.json` for the measurements.

## Reproduce

Use unused output paths in WSL. Both runs require the original pre-hybrid parent. Each exports fresh and practiced writer snapshots, training records, comparisons and file hashes. See the [base guide](SERENA_BASE.md) to attach the first writer and run the integrated checks.

```sh
source .venv-gpu/bin/activate
store=/mnt/d/Skynet-Training
parent="$store/serena-base-20261212"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES="" python -m serna.hybrid_comparison --base "$parent" \
    --controller-seed 731 --seed 921417 --steps 20 --output "$store/repeat-plasticity-a"
CUDA_VISIBLE_DEVICES="" python -m serna.hybrid_comparison --base "$parent" \
    --controller-seed 1247 --seed 619305 --steps 20 --output "$store/repeat-plasticity-b"
```

The recorded outputs are `serena-plasticity-study-20261212` and `serena-plasticity-study-20261212-repeat` under that store.
