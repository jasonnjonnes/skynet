# Serena's two-hour English class

**Current behavior.** The original run described below stopped after the checkpoint at step 7,152. New runs and resumes also use [paired multi-turn lessons](SERENA_RECEPTIVE.md) after each 16-example block. These add time to each block. The original linear passage exams remain a separate measure. The additional conversation exams use the Studio observation path, and training now also updates the native memory projections and action heads during sleep. Resuming an older checkpoint begins with conversation pair zero. Passage token counts retain their original meaning. See `conversation_tokens` and `receptive_pairs` in the progress record for the extra practice.

**Question.** Can Serena improve her reading and answering of English questions while a neural writer directly edits the regional core? This is a single-class feasibility run. Comparing the earlier invented-word accuracy against this English exam would confound both the task and the learning rule.

## What is trainable?

The starting generation is `9e8da6451d5c`. A private copy receives the previously practiced 8,612,675-parameter metaplastic writer from the first expanded lineage, generation 3 (`7ed3c35119fd`). This is the same writer used in the [grounded language trial](SERENA_GROUNDED_LANGUAGE.md). Its earlier practice used gradients.

During an awake lesson, PyTorch autograd stays off. Physical values in the following core tensors are **editable**.

- The active 1,024 rows of the tied input and output token table receive neural writer proposals. The positive and competing responses share signed feedback. The counterweight is distributed across the rest of the predicted vocabulary. Scaling caps the peak absolute change per lesson at about 0.00008.
- One of 16 blocks is visited in rotation. The writer receives that layer's recorded local input and speech residual at up to four surprising positions. Each of its six regional tiles in the output projection can change. The maximum proposed projection change is 0.00006 per coordinate.
- The local output correction also drives changes in coactive value, gate and output pathways. Each firing group considers 24 strongly activated units. A programmed local association rule maps the writer's correction into that group's packed weights. This bridge is experimental. Silent groups stay untouched.

Unfreezing here means allowing direct persistent writes. Each lesson is selective. Input projections, cross-region tiles, the reasoner and other unaddressed parameters keep their starting values. There is no optimizer stepping all 2.75 billion core parameters. A count of changes includes repeated writes to the same coordinate. `training.json` reports changes to each group by layer and region.

The neural verifier predicts token confidence before seeing the corresponding outcome, then assesses the proposed change. On this path it receives the same speech distribution in both forecast channels, because there is one persistent readout. Feedback modulates writing. The training loop does not reject an edit for a temporary score drop.

Every 16 lessons, sleep trains the shared writer on the effect of a lexical write on the next experienced lesson. It replays the penultimate lesson with its saved pre-update table and predicts the last lesson's observed tokens on saved hidden features. This estimates the readout effect only. It does not differentiate through the whole regional computation or through the group edits. The verifier's token head also learns from the two lessons' correct and incorrect forecasts. Only the writer and token head get backpropagation. The writer optimizer persists between sleeps.

## Curriculum and teacher

The scheduler reserves a review opportunity every fifth lesson. Durations count time spent on teaching and sleep. Checkpointing, loading and exams add wall-clock time.

| Active minutes | Focus | Authored exercises | SQuAD | ROPES | Prose | Dialogue |
|---|---|---:|---:|---:|---:|---:|
| 0–30 | Speakers, pronouns, word meanings, transfers | 60% | 10% | 0% | 15% | 15% |
| 30–60 | Add negation, spatial and time relationships | 45% | 15% | 10% | 15% | 15% |
| 60–90 | Add quantity changes and scientific scenarios | 35% | 20% | 15% | 15% | 15% |
| 90–120 | Interleaved practice across all nine topics | 40% | 15% | 15% | 10% | 20% |

Percentages describe the random draw for new lessons. Pools cycle when exhausted. The existing local tokenizer admitted 9,000 authored exercises, 1,217 SQuAD and 4,163 ROPES examples, 8,607 prose continuations and 2,260 dialogue turns. Prose and conversations come from the local overnight training mix. Reading records come from the local foundation dataset. Some ROPES examples retain just one background sentence chosen by word overlap plus the complete situation. This can omit important evidence.

The teacher uses authored solutions and dataset answers. On scheduled oral questions and retries Serena attempts a free answer before the teacher reveals the reference. No option list, target length, reference or explanation enters generation. The teacher compares trimmed, case-insensitive text, decreases answer emphasis after correct attempts and queues mistakes for review after at least 16 steps. A sample of successes returns after at least 48 steps. Oral generation stops at a newline, end token or 12 tokens, which can truncate long correct responses. Labels can have synonyms that the exact check misses.

All lessons use causal next-token forecasts. The continuation receives more emphasis than the surrounding text. The nine authored topics include explicit explanations. Corpus examples teach from the supplied text and continuation without an invented rationale. A single causal forward pass scores the next tokens given the teacher prefix, so token accuracy during study and completely free generation measure different things. Generated attempts are never turned into training targets.

## Testing and persistence

Each 60-question panel includes 36 authored items and 24 authentic reading questions. Generated names, objects, places and templates are partitioned by split. Reading question documents are separated by source group. The original model may have encountered related text in earlier projects.

The core starts each question in a fresh state. The evaluator records answer loss per token, ranks four separately scored continuations, removes the passage and repeats the comparison, and saves examples of free responses. Some reading distractors are automatically generated from other real answers. These are experimental comparisons. Some ROPES questions are effectively binary. The 25% nominal chance level is only a reference.

The initial test and the final test after a verified reload use the same panel. No exam answer, score or sample is sent to the teacher or used to select a checkpoint. Validation runs after 256 lessons and every 20 active minutes. Standalone base generations are saved at approximately 40 and 80 active minutes, and after 120 minutes. The active generation and chat database are left alone. Matching checkpoint metadata also preserves the course schedule, review queue, and classroom writer optimizer.

## Files and reproduction

The Dec 13 run began teaching at 12:34 p.m. Central. Before training, Serena ranked 13 of 60 test answers first and matched none of 12 free responses. The separate validation panel remained at 15 of 60 after 256 lessons, with average answer loss moving from 4.753 to 4.717 nats per token. The passage contributed one additional correct ranking at both checks. This small early change in loss does not demonstrate improved reading accuracy. See the run files below for subsequent measurements.

The Windows run directory is `D:\Skynet-Training\serena-school-20261213`. `run.log` and `errors.log` capture the process. In `class`, see `metrics.jsonl` for 16-lesson summaries, `teacher.jsonl` for attempted answers, `initial-test.json` for the baseline and `checkpoint-7152/base` for the last saved model. A completed run would additionally write `reloaded-test.json`, `complete.json` and `final/base`.

Run from this checkout in WSL with the original active base. Use a fresh output directory each time. To continue an interrupted class, add `--resume /path/to/checkpoint-N` pointing at a complete snapshot directory and keep the original two-hour target, seed and datasets. The new run's initial evaluation measures the resumed state.

```sh
source .venv-gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
store=/mnt/d/Skynet-Training
python -m serna.language_school --hours 2 \
  --archive "$store/serena-learner-benchmark-20261213/0-2048-loop" \
  --text "$store/serena-overnight/data" --output "$store/serena-school-repeat"
python -m unittest discover -s tests -p 'test_language_school_*.py'
```
