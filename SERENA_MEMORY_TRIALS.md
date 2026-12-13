# Serena | Correcting an experience and recalling unfamiliar words

**Keep the original checkpoint.** These small trials support further work on targeted memory writes and rehearsal. They do not establish autonomous learning. The replay study, memory writer and regional feedback gate test different parts of the system.

## What the new writer does

The [previous reader](SERENA_RESEARCH.md) answered none of the questions with unseen destinations correctly. Its decoder could memorize ten answer strings. The new writer learns which token features to use as a cue and which ordered span to store. Each completed sentence is an event. The code supplies sentence boundaries. It does not identify the person, mark the answer span, provide answer choices, or parse the question into a database lookup.

A small convolutional network sees frozen Serena features and estimates salience, span starts and endings. A fixed distributed code for each vocabulary token keeps its identity available during the write. This is an adaptation of the copying idea in [pointer-generator networks](https://aclanthology.org/P17-1099/). The vocabulary is still finite. Previously unseen combinations of existing subword tokens can be recovered. The maximum answer is 11 tokens including the end marker. Every write uses an address and ordered token features. The delta version subtracts the prior value at the address before applying the change, following the [fast-weight delta rule](https://arxiv.org/abs/2406.06484). The additive control accumulates every value.

The writer has 65,814 trainable parameters. Its state uses eight 128 by 128 float32 matrices, 512 KiB per independent experience. This matches the regional fast-weight dimensions. The encoding is different, so the adapter keeps a separate bank. **These are temporary weights, separate from the 2.75 billion core parameters.** The stored span codes preserve wording and should not be treated as a privacy mechanism or as evidence of semantic abstraction.

## Restart results

I trained each writer for 400 updates using 32 four-question experiences per batch. The additive and delta comparisons use the same initialization per seed, training examples and minibatch schedule. The varied curriculum uses the same people, answers and example order with different sentence forms and intervening clauses. The varied runs were on CPU, the original runs on GPU. This is a matched step budget, with different token counts and hardware.

The writer trained on synthetic examples. I excluded both the challenge names and all 32 target destinations from supervised training. The original language model may have seen real words in earlier pretraining. The development set and restart audit use different draws from the same vocabulary and templates. These tests measure repeatability within a controlled task. They do not measure open-ended comprehension.

The writer processes the first two sentences and uses those weights as the prior for the remaining sentences. Another Python process loads only the saved matrices as episodic input. It receives the question and scores the entire 1,024-token vocabulary at each output position. The evaluator separately rebuilds labels and normalizes the generated text. Four queries cover one correction, two stable facts and an absent person, in randomized order. Any error loses the whole experience.

Each cell counts **fully correct experiences out of 80** in seed order 7, 19 and 41. All seeds use the same held-out items. The final column counts individual questions across the three varied runs.

| Condition | Additive | Delta | Delta with varied sentences | Varied, individual answers |
|---|---:|---:|---:|---:|
| Unseen real locations | 45 / 44 / 30 | 66 / 76 / 70 | 79 / 76 / 65 | 938/960 |
| Invented locations | 29 / 32 / 19 | 64 / 76 / 68 | 77 / 73 / 63 | 931/960 |
| Intervening clause | 15 / 0 / 2 | 0 / 2 / 0 | 30 / 64 / 45 | 829/960 |
| Place before person | 1 / 0 / 0 | 0 / 5 / 0 | 21 / 65 / 54 | 835/960 |
| Different statements and question wording | 1 / 0 / 8 | 0 / 0 / 0 | 17 / 12 / 2 | 602/960 |

A missing person accounts for one in four questions. Excluding these easier abstentions, the varied writer got **692/720 positive invented answers** and **699/720 positive real answers**. It still frequently failed when asked a differently worded question. A separate syntax-held-out panel is needed before making any claim about generally understanding relations.

### Did the memory cause the answer?

Only the memory changes in these interventions. On the varied reader, the correct matrix produced 220/240 complete real-location experiences. Empty matrices, cross-example shuffles, omitted corrections and rotated destinations all scored 0/240 against the current facts. Omitting the update gave 0/240 on just the corrected person, while 468/480 stable answers survived. Rotating the facts while keeping all people and query strings fixed yielded 0/720 original positive answers. Re-scoring against the rotated facts gave 220/240 complete experiences. The reader follows the information in its memory, including misinformation.

I added an inference boundary pad so the longest neighboring example cannot alter the convolution at the end of a sentence. The restart numbers use the corrected evaluation. The pre-fix development figures and the first audit are superseded.

## Replay and forgetting

The rehearsal study continues the **previous** saved 612,994-parameter delta writers. Each of three seeds starts from the same checkpoint for all policies and gets 96 updates on object possession after previously learning locations. The current examples are identical across methods. Every step has 48 new questions. Both replay arms also score 16 old four-question groups and rehearse four. Uniform replay ignores the scores. Weak-item replay selects the highest mean loss per answer token, without consulting evaluation answers. The no-replay arm processes fewer total examples. The old-training sentinel is diagnostic here. Optional rollback restores weights and optimizer moments together and is unit tested.

| Policy | New object cases, /288 | New people with objects, /288 | Old corrections, /576 | Old simple bindings, /288 |
|---|---:|---:|---:|---:|
| No replay | 286 | 188 | 0 | 0 |
| Uniform replay | 287 | 176 | 574 | 288 |
| Weak-item replay | 288 | 201 | 575 | 288 |

All entries require all four questions correct. Old-task success was perfect before the new task. Zero complete cases still permits some individual answers to be right. The strongest result is preservation through rehearsal. The one-case gap between the replay methods on old corrections is negligible. On unfamiliar names, weak versus uniform scores were 71 vs 58, 67 vs 61 and 63 vs 57 out of 96. A separate corpus is needed to test generalization. This intervention was motivated by [human replay research](https://www.nature.com/articles/s41467-018-06213-1). It is supervised rehearsal and does not simulate sleep or directly detect gradient conflicts.

## Should the native network suppress its feedback?

I trained three small gates using 256 training documents. Each saw only the subconscious and prediction vectors after the first 64 tokens. Their training targets were the actual difference in next-token loss with and without those two feedback pathways. All other state, including recurrent history and memory, stayed fixed. At evaluation the gate commits to a binary decision before the next chunk is scored. Both possible outcomes are measured, so selecting a score is equivalent to applying that gate for this one handoff.

Each domain has 64 held-out documents and 4,096 scored targets. Lower average negative log likelihood in nats per token is better.

| Domain | Native | Muted | Fixed half strength | Learned | Shuffled decisions |
|---|---:|---:|---:|---:|---:|
| Dialogue | 1.777500 | 1.777735 | 1.776908 | 1.778213 | 1.778235 |
| Stories | 2.748135 | 2.751328 | 2.748864 | 2.750165 | 2.749554 |

The gate admitted feedback on 34-45% of dialogue and 48-58% of stories. It did not consistently distinguish good interventions from bad ones. Its difference from shuffled decisions spans zero on both domains under a paired eight-document block bootstrap. An independent implementation check cross-fitted gates on earlier paired outcomes. It also showed no convincing gain. These checks reuse documents and do not count as independent replications. The learned gate remains experimental and disabled for ordinary training.

## Can Serena use the resulting memory?

The real model check loads the frozen 2,749,479,496-parameter checkpoint and its existing 3,200-step language overlay. It uses the original delta writer with seed 7, chosen before evaluating this bridge. A 73-parameter adapter learns a bounded blend of the native hidden state and a direction computed from the memory reader's distribution over the active 1,024-token vocabulary. Serena's actual tied speech head scores the result. This is a late connection into the output. It does not route the recalled features through the regional reasoning loop.

The bridge receives 40 optimizer updates on 128 separate synthetic training questions. Teacher forcing is restricted to fitting that adapter. During evaluation the writer only sees each passage. The language model receives a question and then its own generated tokens. The reader receives the same question and the stored matrices. No choices, passage text or gold answer prefix enter the language model during evaluation.

| Held-out panel | Reader alone | Frozen core without reader | Regional output with reader | Complete groups with reader |
|---|---:|---:|---:|---:|
| New real destinations | 46/48 | 0/48 | 46/48 | 10/12 |
| Invented destinations | 46/48 | 0/48 | 46/48 | 10/12 |
| Unfamiliar phrasing | 22/48 | 0/48 | 22/48 | 0/12 |

The reader's scores and the combined scores were identical on all three panels. The muted core does not get the source passage, so zero correct shows lack of access to these facts. It is not a fair comparison against a full-context reading model. On the rephrased panel the combined model got all 12 missing-person questions but **zero of 24 unchanged facts**. A score containing correct abstentions can hide a failure to bind facts.

On the standard panel shuffled matrices gave 8/48, empty matrices 12/48 and rotated facts 12/48 against the original labels. Old matrices still gave 35/48 overall, but **zero of 12 corrections**. Correct memory recovered 11 of those 12. Changing only the scoring key to the actual contents of the stale or rotated matrices yielded 46/48 for each. Thus the signal can steer generated speech, even when stale. There is no evidence here that the core independently reasoned over it, improved it, or stored it permanently. This check uses one writer seed and a small sample.

## Decision for the next small run

Keep the delta writer and compare weak-item replay with a matched uniform replay control. Keep the learned binary gate off. Test whether the memory can influence processing *before* the last speech projection. Give the same inputs to a reader-only control and a full-context comparison. Include unseen relation types, paraphrases, distractors, a claim contradicted by a later observation and a question that requires combining two facts. Measure stable facts, corrected facts and abstentions separately. Requiring a gain over the reader alone on the two-fact questions would test a contribution that a copy mechanism cannot supply by itself.

## Try the standalone reader

Run in WSL from the repository with the existing GPU environment activated. This example runs on CPU and each line starts a separate process. New filenames preserve rollback points. The reader is designed for short location sentences. Ordinary language or other domains may produce plausible wrong answers.

```bash
source .venv-gpu/bin/activate
P=/mnt/d/Skynet-Training/serena-short-trials
R=/mnt/d/Skynet-Training/serena-memory-transfer
C="$P/clean.safetensors"
W="$R/span-b/delta-7.safetensors"
T=$(mktemp -d)
python -m serna.try_memory --cache "$C" --writer "$W" --write "Helen went to the airport. Peter went to the chapel. Robin went to the depot." --output "$T/first.safetensors"
python -m serna.try_memory --cache "$C" --writer "$W" --memory "$T/first.safetensors" --ask "Where is Helen?" "Where is Peter?" "Where is Bruce?"
python -m serna.try_memory --cache "$C" --writer "$W" --memory "$T/first.safetensors" --write "Then Helen walked to the zelvo." --output "$T/next.safetensors"
python -m serna.try_memory --cache "$C" --writer "$W" --memory "$T/next.safetensors" --ask "Where is Helen?" "Where is Peter?" "Where is Bruce?"
```

Observed answers were airport, chapel, unknown and then zelvo, chapel, unknown. A saved session contains one matrix plus the writer file digest. The reader still requires the matching trained writer, the shared frozen feature tables and the tokenizer. No original passage or answer list is loaded from the session.

## Reproduce the experiments

The files for this run are under `D:/Skynet-Training/serena-memory-transfer`. The shared source is the cleaned cache and overlay from the [prior trial](SERENA_RESEARCH.md). To repeat the measurements, use the shell variables above and a fresh run folder. Output paths cannot be reused. The optional full model check needs GPU room for the frozen checkpoint. Its calibration and controls take additional time.

```bash
set -eu
R=$(mktemp -d /mnt/d/Skynet-Training/transfer-repeat-XXXXXX)
python -m serna.span_memory --cache "$C" --output "$R/span-a"
python -m serna.span_memory --cache "$C" --output "$R/span-b" --diverse --device cpu --modes delta
for stage in write recall
do
  python -m serna.span_audit "$stage" --cache "$C" --models-dir "$R/span-a" --output "$R/restart-a" --device cpu
  python -m serna.span_audit "$stage" --cache "$C" --models-dir "$R/span-b" --output "$R/restart-b" --device cpu --models delta-7 delta-19 delta-41
done
python -m serna.selective_replay --cache "$C" --start "$P/updates-wide" --output "$R/replay-a" --device cpu
python -m serna.gate_crossfit --cache "$C" --regional "$P/regional.json" --output "$R/gate-crossfit.json"
python -m serna.memory_integration --cache "$C" --output "$R/regional-a" --writers "$R/span-a"
SERENA_TOKENIZER=/mnt/d/Skynet-Training/serena-events-30m/trained/tokenizer.json python -m unittest discover -s tests -q
```

Use the reports in `restart-a` and `restart-b` for the saved-matrix comparisons, `replay-a/report.json` for forgetting, and `regional-a/feedback.json` for the learned gate. The answer check in this run used a separate load with `--bridge-only` and saved results in `regional-answer/bridge.json`. Training and chat defaults have not changed.
