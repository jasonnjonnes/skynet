# Historical mixture containing the original writer

The results below belong to `serena-hybrid-1`. [The independent writer](SERENA_HYBRID_COMPARISON.md) replaced it. Both historical neural and mixture arms began by calling the original writer. In a separate instrumentation of pilot B, the learned proposal accounted for 98.79% of summed absolute term magnitude in the fast update before clipping and separate feedback. That makes this a test of small adjustments to the existing algorithm. The [archived implementation](serna/archived_writer.py) remains available to load those generations.

**In two small synthetic pilots, all three learned writers improved in each of 12 paired exam blocks.** The hybrid gained 1.90 and 1.77 percentage points after sleep. Its lead over the equally trained original writer was 20 answers in pilot A and it trailed by four in pilot B. The evidence supports additional writer training. The extra biological mechanisms have no clear advantage yet.

## Paired writer transplants

[The comparison](serna/hybrid_comparison.py) loads only the original regional writer. Each learned arm starts with its trained weights. Neural and hybrid also share the same initial circuit controller within each pilot. Neural keeps the recurrent writer, activity features and signed feedback while removing the hybrid's explicit mixture of local update proposals. No arm trains a blank writer from scratch.

Each pilot used 20 sleep steps on 180 practice worlds. Sleep backpropagated through the local writer on separate practice queries. Each exam transplanted only the writer into empty 12 × 79 matrices. Live neural writes used no gradients. All arms received the same ordered observations, public inputs and pair products. SGD used one supervised gradient step per observation, with its rate chosen from six candidates on practice data. Fixed rules and SGD had no pretrained writer.

Each pilot tested 6 seeds × 4 families × 6 worlds = 144 worlds. All 12 output bits had to match. Each budget reused the same 32 hidden queries per world, giving **4,608 answers per budget** and **18,432 scores per pilot per arm** across 4, 8, 12 and 16 readings. The repeated scores are correlated. No exam answer entered learning or model selection.

| Arm | A correct before → after sleep | B correct before → after sleep | A / B evaluation seconds |
|---|---:|---:|---:|
| Online SGD | 3,682 (19.98%) | 3,560 (19.31%) | 0.043 / 0.044 |
| Fixed local rules | 1,887 (10.24%) | 1,772 (9.61%) | 0.096 / 0.096 |
| Original writer | 8,602 → 8,947 (48.54%) | 8,344 → 8,700 (47.20%) | 0.955 / 0.899 |
| Neural | 8,620 → 8,939 (48.50%) | 8,346 → 8,683 (47.11%) | 1.073 / 1.032 |
| Hybrid | 8,617 → 8,967 (48.65%) | 8,369 → 8,696 (47.18%) | 1.124 / 1.137 |

Two CPU threads. Hybrid sleep took 3.94 / 4.37 seconds, neural 3.62 / 4.24 and original 2.85 / 3.18. Evaluation times cover one run of each final arm. Compute and prior training differed. These scores cannot establish superiority over full-model backpropagation, language learning or sustained recursive improvement.

## Hybrid transfer and interference

Sleep included switch, parity and conjunction rules. Selectors were withheld from this sleep only. After 16 readings the exam restarted with slow weights alone. Eight fresh examples then reversed one active output while two remained unchanged. The fresh control saw only those eight examples.

| Measurement | Pilot A | Pilot B |
|---|---:|---:|
| Exact at 4 / 8 / 12 / 16 readings, each out of 4,608 | 764 / 2,038 / 3,032 / 3,133 | 740 / 1,986 / 2,937 / 3,033 |
| Exact after reset, out of 4,608 | 3,156 | 3,069 |
| Selector exact across budgets before → after sleep, out of 4,608 | 1,144 → 1,206 | 1,032 → 1,084 |
| Reversed output, retained vs fresh, out of 4,608 | 3,717 vs 3,449 | 3,664 vs 3,407 |
| Selector reversed output, retained vs fresh, out of 1,152 | 706 vs 708 | 670 vs 691 |
| Unchanged outputs before → after reversal, out of 9,216 | 7,911 → 7,805 | 7,829 → 7,861 |
| Previously correct lost / previously wrong gained | 869 / 763 | 726 / 758 |

Prior learning helped the reversed output overall but hurt on selectors. The small net retention changes conceal substantial turnover.

## Integrated GPU check

[The regional check](serna/hybrid_check.py) reopened the 2.75B hybrid generation (`33b0e6c30fd5`) and swapped in pilot B's writers while holding the core fixed. [Each exam](serna/skill_progress.py) started with empty local memory and an empty skill bank. Circuit composition remained enabled. Three seeds (176902–176904) × four families × eight worlds × 32 queries gave 3,072 exact answers per budget. The same questions recurred at all four budgets.

| Writer | Correct after 4 / 8 / 12 / 16 readings | Total out of 12,288 |
|---|---:|---:|
| Original before sleep | 494 / 1,271 / 1,964 / 2,245 | 5,974 (48.62%) |
| Original after sleep | 532 / 1,378 / 2,027 / 2,263 | 6,200 (50.46%) |
| Neural after sleep | 523 / 1,378 / 2,036 / 2,264 | 6,201 (50.46%) |
| Hybrid before sleep | 506 / 1,260 / 1,967 / 2,247 | 5,980 (48.67%) |
| Hybrid after sleep | 521 / 1,362 / 2,036 / 2,266 | 6,185 (50.33%) |

The hybrid gained 205 exact answers across the three seeds, yet the trained original and neural writers scored 15 and 16 more. The separate language regression check reproduced 502/1,024 and a mean negative log likelihood of 2.368147. The older world answer masks changed.

**The initial fresh-law test failed.** On a disposable copy, a delayed correction to “The sky is” changed 256 final projection weights. Only then did the test measure the native predictor on a new law. Serena chose 16 of 32 readings and received 16 separate practice checks. Consolidation changed 196,608 predictor weights. With recall disconnected for scoring, exact answers stayed at **0/64** and correct bits fell from **590/768 to 581/768**. This single before-and-after comparison starts after teaching and cannot isolate the effect of the earlier text correction. It used the first replay schedule, before the follow-up below.

The live checks blocked gradient calls, backward passes and linear solves. Subsequent speech and world sleep trained the writer. Cycle five edited 192,994 regional weights across all six regions. There was no further fresh-law exam after those sleep steps. These interventions left the saved generation unchanged. The report is `D:/Skynet-Training/serena-hybrid-base-20261212-check.json`.

## What happened during native replay?

[The replay diagnostic](serna/hybrid_replay.py) reads the native forecast directly. No task identifier or skill lookup enters scoring. It starts each trial with the same core trained on an older rule, takes 16 observations of a different rule and uses 16 separate practice checks. There is no text intervention. Every rule combines a switch, parity and conjunction on three outputs. It scores 64 new states on the new rule and the same 192 old-rule states after each independent adaptation. The old and new rules can require conflicting answers. The raw predictor gets no cue telling it which rule applies.

A single observation stream previously counted as one of 37 during replay, alongside three archived batches of 12. A single stream could also supply its own mentor prediction. We disabled that self-teaching before the following six development trials (715031–715036).

| Update | New rule exact | Old rule exact |
|---|---:|---:|
| Copy the input | 17.45% | 24.48% |
| Starting predictor | 4.17% | 43.75% |
| One live write | 4.43% | 42.10% |
| Live plus eight passes weighted by stream | 2.60% | 23.26% |
| Live plus eight passes weighted by lesson | 3.13% | 17.01% |
| Live plus eight passes split equally between current and archive | 5.47% | 25.43% |
| Live plus eight passes on current alone | 9.64% | 5.21% |

The eight passes used the previous fitted update's rate of 0.93 and maximum absolute change of 0.002 per coordinate per pass. Based on these development trials, the archived hybrid then used one additional pass at the live rate of 0.12 and limit of 0.00025, split equally between the current lesson and the archive. The learned direction and protection still vary with experience. This local replay is separate from the later sleep training of the writer.

### Confirmation on eight further rules

The second GPU run used seeds 835291–835298. Each trial started from the saved weights. The old panel is repeated across adaptations. The three affected outputs are the ones that may change under the new rule. Their individual scores help distinguish a learned dependency from copying unchanged inputs.

| Update | New rule exact out of 512 | Affected outputs correct | Old rule exact |
|---|---:|---:|---:|
| Copy the input | 101 (19.73%) | 60.29% | 24.48% |
| Starting predictor | 24 (4.69%) | 58.53% | 43.75% |
| Live alone | 25 (4.88%) | 58.40% | 43.03% |
| Previous eight passes by stream | 21 (4.10%) | 58.98% | 30.47% |
| Revised single balanced pass | 27 (5.27%) | 58.20% | 42.97% |

The revised schedule preserved most of the old score. It gained three new answers over the starting predictor and two over the live write alone. Accuracy on the affected outputs dropped slightly. Plain copying still beat the native predictor on these new rules. This supports a narrower conclusion about limiting interference. It leaves reliable learning of new dependencies in core weights unresolved. The raw runs are `serena-hybrid-base-20261212-replay.json` and `serena-hybrid-base-20261212-confirm.json` under the training store.

## Archived artifacts

The historical runs under `D:/Skynet-Training` are `serena-hybrid-eval-20261212` and `serena-hybrid-eval-731`. Each holds `plan.json`, `results.json` and writer snapshots. The old integrated checkpoint remains at `serena-hybrid-base-20261212`. The current comparison harness uses fresh architectures and a separate archive control, so its result format differs from the historical runs.
