# Short-term lexical recall

The [30-minute language run](SERENA_DEVELOPMENTAL.md) ended with a consistent mistake. Reversing the facts changed the regional model's scores, yet it preferred the same name in both versions of every story. On 16 pairs where the two names broke into different numbers of tokens, the more segmented name won all 16 times.

This trial asks if a learned, session-local memory can help the model say a word it has just heard. The deployed regional generation stays unchanged. The experiment uses the saved child `f325529954ef` from the language run with optional, separately stored weights.

## What the system can see

- The normal regional model processes the user's actual messages, with its existing writer, verifier, memory and action decision. The action decision happens before the optional recall readout. The readout never changes WAIT to SPEAK.
- A bounded buffer holds at most 64 lexical units from the last six user messages, including the current one. The checkpoint's own pre-tokenizer supplies word boundaries. A unit can have up to 12 subword pieces. Overlength and special-token units are skipped. This is short-term storage of token IDs. It expires as new messages arrive, survives reopening the same Studio session and never enters cross-session consolidation.
- The readout uses the frozen regional token embeddings. A bidirectional GRU reads the completed turns, with message age and similarity to the current turn. Learned attention assigns probability to every recorded unit and to continuing with ordinary speech. There is no role parser or list of candidate names. The readout has no access to teacher answers, task type or an evaluator's alternatives during generation.
- A copy emits a single lexical unit and an end token. At each generated token, the decoder sums the contributions from all still-compatible copies and the ordinary full-vocabulary language model. The probabilities update from the emitted prefix. This preserves names that split into multiple pieces.
- Training used supervised backpropagation on 194,903 new parameters. A target word gives credit to all of its occurrences. A fallback label teaches the system to leave a reply to the regional model. The core, writer, verifier and action weights stayed fixed. The readout can solve a short recall task through its own attention. This run cannot establish independent learning by the core or the subconscious.

## Experiment

Two runs used seed 24117. The first sampled 32,000 generated examples for 1,800 updates. The second included variable clauses, modifiers and more phrasing, with 40,000 examples, 2,300 updates and batch size 64. The latter includes 4,245 fallback examples. The different budgets and data prevent attribution to one individual change. A fifth of training examples came from the existing training split of the synthetic stories.

On component-only validation with seed 10987, the first and second runs solved 3 and 7 of 16 complementary scenes. The earlier-style validation exercise dropped from 34 to 22 correct words out of 64. The second run was selected for the complementary test before looking at the test results. Validation examples informed the expanded training exercise. The test covers related grammatical structures.

Each test history presents two user messages followed by a question. Earlier messages are observed without generating a response. The grader forks the same state for both readouts. For each version it first generates without options, then scores two continuations on separate branches. The 12-token diagnostic bypasses the choice to stay silent. For the normal policy score the grader honors the model's action. In these panels the only final actions were ASK, which can emit text, and WAIT, which cannot. Silence counts as a miss. The control reproduces all 64 earlier answer scores and actions exactly.

| Measure | New scenes, core | New scenes, recall | Earlier exam, core | Earlier exam, recall |
| --- | ---: | ---: | ---: | ---: |
| Correct continuation preferred | 32/64 | 58/64 | 32/64 | 42/64 |
| Both rankings correct after the swap | 0/32 | 28/32 | 0/32 | 16/32 |
| Exact generated word if decoding is requested | 0/64 | 58/64 | 0/64 | 27/64 |
| Exact word with the normal action policy | 0/64 | 37/64 | 0/64 | 12/64 |
| Both words correct with the normal policy | 0/32 | 17/32 | 0/32 | 6/32 |

The new exam has 16 scenes. Each requires both directions of a question under both versions of the facts, for four correct answers. Always naming the first person scores 32/64 individual answers, 16/32 reversed pairs and 0/16 complete scenes. The readout got 12/16 complete scenes when decoding was requested and 6/16 under the normal policy. The control got zero in both conditions. The 64 questions share facts and templates, so treating them as 64 independent samples would overstate precision.

No opening story or full episode appeared in the added training set. The four new exam names were absent as training answers. On the 40 cases with unfamiliar question wording the readout produced 34 exact answers when decoding was requested and 26 under the normal policy. The other 24 reused question wording with different facts. Those scored 24 and 11 respectively. None of the previous panel's 64 question strings appeared in the added lessons.

The earlier exam covers eight skills. The normal action policy yielded eight correct replies on eight participant questions, two on corrections and two on event order. It yielded no exact replies on reference, ownership, inference, prediction or spatial questions. The action policy stayed silent 36 times. On the new panel it stayed silent 21 times.

The new panel used four one-token names. A separate CPU test of the attention head alone changed only the names in the same sentences. Its top memory position identified the correct name on 57/64 original examples, then 50/64, 40/64 and 56/64 using three other rosters with three to six tokens per name. These are sensitivity checks on the same scenes. They show that the result remains sensitive to spelling.

## Everyday dialogue

The follow-up used 12 fresh conversations per condition with normal replies allowed after each turn. Eight had a single known target. The control gave zero correct final replies. With recall enabled Serena answered one correctly and stayed silent on seven. She identified Tomas when asked who spotted Kira. She still gave no answer when asked what the speaker was making for dinner. In a separate check the recall component alone picked Serena instead of soup. Its top choice was correct on only two of those eight prompts.

The other four cases tested missing information, topic changes and ordinary requests. The readout could interfere with open-ended speech. On a request for ideas for a day off, the experimental reply was just “tomorrow”. The normal model began a sentence instead. This is why the readout stays optional. Further work should test whether the same relationships can be tracked through varied conversations, paraphrases and corrections, and whether recall can reliably leave ordinary requests to the speech model.

## Reproduction

The archived directory is `D:\Skynet-Training\serena-recall-20261213`. The selected run is in `varied`, the earlier one in `fit`, and the actual responses, target scores and actions in `exam`. Run the following in WSL from the repository using a new output path.

```sh
source .venv-gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
store=/mnt/d/Skynet-Training
base="$store/serena-developmental-7152-20261213/run/base"
trial="$store/serena-recall-repeat"
python -m serna.recall_train --base "$base" --output "$trial/varied" --varied --count 40000 --steps 2300
python -m serna.recall_trial --base "$base" --fit "$trial/varied" --output "$trial/exam"
python -m serna.recall_stress --base "$base" --fit "$trial/varied" --output "$trial/exam/stress.json"
python -m serna.recall_dialogue --base "$base" --fit "$trial/varied" --output "$trial/exam/dialogue.jsonl"
```

To use the saved experiment in Studio without retraining, use the same `base` and `store` variables.

```sh
python -m serna studio --base "$base" --recall "$store/serena-recall-20261213/varied/recall.safetensors"
```

The option is off by default. The experimental Studio uses a separate database by default, binds the recall file to the original generation and distinguishes snapshots by the hash of the recall weights. The trial does not activate a new default model.
