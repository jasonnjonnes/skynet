# Delayed correction, neuron groups and wider core updates

**The new paths ran on the 2.75B regional model. Serena did not learn multiplication in this pilot.** Across all five conditions she answered zero of the six held-out multiplication problems correctly. The policy rejected every long-term promotion. The source checkpoint and chat defaults are unchanged.

## What changed

[GradeBook](serna/learning_evidence.py) records a prediction before the teacher can grade it. A ticket links the prediction to the later correction even if feedback comes back out of order. It records the chosen answer, its probability, the gap to the second choice, normalized entropy and a smoothed hit rate for that task domain and confidence bin. The hit rate starts at 1/2 and each distinct problem contributes once. The current policy requests help below 75% confidence, a 30-point margin or 70% historical reliability. The experiment graded all attempts to keep the examples identical.

The [arithmetic teacher](serna/arithmetic_teacher.py) uses repeated addition, then separately checks the result and every subtotal against multiplication. An invalid explanation cannot enter the writer. The signed error is correctness minus the original probability of the chosen answer. Surprise is one minus the probability assigned to the verified answer. Both scale the correction. A confident mistake can generate a strong update. A confident guess alone can never authorize permanent learning. For open-ended subjects a trusted external grader still needs to be supplied.

The [hierarchy](serna/plastic_hierarchy.py) has four lifetimes. The historical multiplication pilot rejected any loss of a previously correct check. The current policy counts gains and losses on the promotion panel. An edit must produce a positive net gain and meet the evidence requirements below.

| Lifetime | What receives the update | Evidence required |
|---|---|---|
| Temporary | Fast regional matrices | A raw observation can leave a small, disposable trace. Only checked feedback and an accepting verifier advance the learning branch. Reset discards traces and pending tickets. |
| Lasting memory | Memory-region slow weights | At least one distinct graded lesson, improved recall with probability at least 0.50 after clearing transient state, and at least one previously correct retention check. |
| Expandable skill | Language, reasoning and prediction weights | At least three verified lessons, three successful fresh checks at probability at least 0.60 including a gain, and at least two previously correct retention checks. |
| Core | Individual model parameters in four writable regions | At least eight verified lessons, the transfer criterion plus three successful independent replication checks at probability at least 0.75 including another gain, and four previously correct retention checks. |

Each required exam group must also pass at least 75% of its checks above the confidence floor. The net gain counts recall and retention for a memory, transfer and retention for a skill, and transfer, replication and retention for a core change. Repeated training successes therefore cannot offset core damage. A tie holds the edit for more work. The pilot deliberately requires known-good retention examples. With zero correct addition answers at baseline, a permanent write could never pass. The tests use scripted grades to exercise positive promotion, retrieval, commit and undo separately from the empirical learning experiment.

The [skill library](serna/skill_library.py) grows by adding versioned matrices and numerical cues. It supports similarity-based retrieval with abstention, exact history rollback, and exclusive Safetensors saves. A single library uses one compatible adapter layout and a caller-defined space identifier. Store each fitted bridge with its matching library. The study hashes the checkpoint configuration, layer and bases for the space identifier. This does not hash every base weight. A session consumes one context, with no background training.

## How groups control actual weights

[Functional grouping](serna/functional_groups.py) clusters neuron activity and outgoing connectivity for inputs, and correction errors and incoming connectivity for outputs. It uses signed cosine clustering so neurons with opposite but aligned responses can share a coefficient with opposite signs. Each writable region has 12 input and eight output groups. The existing writer now operates on their pooled signals. One coefficient controls an entire group-to-group connection pattern. Group membership was fitted once per experiment using only practice data. The writer itself was frozen, so this tests a new representation rather than a newly pretrained optimizer.

For checked writes the maximum rate is 1.0 in memory, 0.8 in reasoning and prediction and 0.5 in language. The subconscious and monitor regions receive zero. The separately registered verifier and writer parameters also remain frozen. The older unconstrained research paths are still available for comparison. The hierarchy is opt-in.

| Direct preview on the functional branch | Actual changed weights | Result |
|---|---:|---|
| [Highest individual changes](serna/core_consolidation.py) | 512 | Reverted |
| [Whole connected blocks](serna/group_consolidation.py) | 29,305 | Reverted |
| [Wide neuron paths](serna/wide_plasticity.py) | 65,814 | Reverted |

The wide path makes **1,711,276,032** value, gate and output parameters eligible across 16 layers. It takes the strongest direction from each regional slow matrix and selects up to two aligned hidden neurons per writable region per layer. It changed representable values along 128 paths in this run. Reusing directions measured at the final layer in earlier layers is a heuristic. The maximum individual change is 0.002 after dtype rounding. Each proposed change was applied temporarily to a dedicated model instance, evaluated without the external adapter, then restored. All three direct previews scored zero correct out of 30 checks comprising 16 accepted practice items, six validation problems and eight addition checks. They never saw the final test set for approval.

## What Serena actually learned

The [exam](serna/teacher_exam.py) scored every two-digit string from 00 to 99 using the same format and all ten possible tens prefixes. Probabilities are conditional on digit-only choices. This is a constrained numerical task. It does not measure free-form generation. Serena chose 19 on 43 of 44 initial questions and 12 once. All answers were wrong. Every practice attempt met the criteria for seeking feedback.

All 24 practice decisions were recorded before grading. Each correction supplied the answer's tens and units, followed by a second two-digit teaching example. The worked condition showed running additions and asked for the last sum. The answer-only control repeated the original question. No test prompt contained worked steps. Reversed multiplication pairs and worked prefixes were kept out of the six held-out problems. That made the test an extrapolation toward larger operands. The same trained verifier and writer were used throughout.

| Writer input | Accepted temporary corrections | Practice exact | Test exact | Test loss improvement in nats |
|---|---:|---:|---:|---:|
| Individual representative connections | 17/24 | 0/24 | 0/6 | -0.00833 |
| Random groups of matched sizes | 10/24 | 0/24 | 0/6 | -0.00032 |
| Functional groups with worked steps | 16/24 | 0/24 | 0/6 | -0.01419 |
| Functional groups with answers only | 18/24 | 0/24 | 0/6 | -0.01687 |
| Original dense projection | 14/24 | 0/24 | 0/6 | -0.00020 |

Positive loss improvement would mean higher probability for correct answers. The original test loss was 5.99437 nats. The conditions had different acceptance counts because the verifier judged each proposed edit. This compares complete systems, without isolating the effect of grouping alone.

For 4 times 4, Serena initially gave 19 a probability of 17.15% and 16 a probability of 4.76%. The teacher checked the sequence 4, 8, 12, 16. The functional branch accepted the temporary correction. After all 24 lessons the probability of 16 was 4.99% and 19 was still the top answer. The other six validation and eight addition checks also remained incorrect. Every fresh session loaded an empty approved library and reproduced the original score report exactly. No positive arithmetic retention was demonstrated.

## Reproduce

The inputs are the standalone verified model and its bundled tokenizer. Original results are in `D:/Skynet-Training/serena-plasticity/`. The plan, initial predictions, per-condition group mappings, decisions and grades are saved there. Use a fresh directory for a repeat.

```bash
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/teacher-repeat-XXXXXX")
python -m serna.teacher_exam --checkpoint "$D/serena-verifier/regional-verified" --store "$P"
python -m unittest discover -s tests
```

For another domain, create the frozen model's `verified_learner`, fit or load a bridge, then call `system.plastic_session(checker, space, domain)`. The application owns the trusted grade checker, conversion of the grade to observations, separate exam cases and a dedicated model instance for previews. Use `predict` before feedback, `correct` after grading, and `promote` for memory and skills. `integrate` defaults to preview only. Use `mode="wide"` for all layers or `mode="group"` for disjoint group blocks at the selected layer. Only an explicitly committed and approved patch alters the active instance beyond a preview. Save that patch or export a new checkpoint for persistence.
