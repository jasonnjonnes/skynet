# Serena's language and comprehension trial

The trial starts from an existing generation and saves to a new directory. It never promotes its output to the active model. The first run uses checkpoint 7152 from language school, with 1,800 seconds for training. Reading the checkpoint, saving it, reloading it and grading both versions take additional time.

## What learns

The main optimizer uses backpropagation through the regional core, active token embeddings, recurrent transitions, memory operations and reasoning drafts. The full model runs on the GPU. AdamW holds state for about 135 million shared parameters plus four selected regional groups at a time. Group selection rotates every four updates within the 768 groups. This lets a 12 GB GPU train a subset of the wide matrices on each step. It does not guarantee that every group changes during a short trial.

The shared writer participates in differentiated memory operations. Its own parameters learn separately during sleep, first after step 8 and then every 128 steps. A fresh training pair goes through the live chat path twice, once with the original memory write and once with that write omitted. The difference in later answer preference supplies feedback. Sleep also trains native memory projections, the action policy and the neural confidence verifier. The main language pass uses batched token windows. It omits Studio's per-token speech edits. This experiment combines supervised learning and sleep, so a gain cannot be attributed to the writer alone.

## Lessons

Target shares use the input token count. They exclude teacher replies and sleep. Each lesson starts from a fresh state.

| Share | Exercise |
| ---: | --- |
| 30% | Predict the next tokens of stories and expository writing, including math |
| 25% | Read two versions of a story, with the same words and different relationships |
| 20% | Predict replies to short everyday requests |
| 15% | Answer passage questions from [SQuAD](https://arxiv.org/abs/1606.05250) and apply relationships to new situations from [ROPES](https://arxiv.org/abs/1908.05852) |
| 10% | Revisit relationship topics weighted by recent training loss |

The reading pool contains 8,000 SQuAD and 4,565 ROPES questions. The time budget determines how many are actually used. The model carries state between long passage chunks. Backpropagation stops at the chunk boundaries in the prefix. Up to three questions share the passage state, each on a separate branch so earlier answers cannot help. Paired stories alternate between a single prompt and separate turns, with extra practice across turns. The contrast compares each candidate to itself under the two histories. A fixed preference for one name cannot improve that term.

## How to read the exam

For each of 32 held-out pairs, the question stays fixed and the facts switch the correct answer. The grader scores both continuations independently, with no list of choices in the prompt. Only the separate three-turn conversation records spontaneous replies, including silence.

- **Solved pairs** count how often the correct continuation wins in both histories. Preferring the same person every time can give 50% individual accuracy and zero solved pairs.
- **Ordering** counts shifts in the right direction even if the winner stays the same. **Erased** starts at the question and swaps the labels on identical scores. Its zero shift follows by construction.
- **Live** uses Studio's multi-turn listener. **One prompt** uses a common speech-only pass without memory writes. Several mechanisms differ between them, so this is a diagnostic comparison.
- **Retention loss** is mean negative log probability over 203 tokens in eight short English sentences. Lower is better. It is a small language check, separate from comprehension and conversational ability.

Checkpoint 7152 scored 32/64 individual rankings and 0/32 solved pairs in both modes. Ordering was 13/32 live and 16/32 with one prompt. English loss was 3.9352. Contrast these with the reloaded child on exactly the same panel. A positive result will still need replication with different stories and training seeds.

## Completed 30-minute run

The 13 December 2026 trial saved and reloaded generation `f325529954ef`. It completed 1,109 updates and nine sleep cycles. Training saw 81,034 input tokens, 33,244 teacher reply tokens, 64 SQuAD questions and 11 ROPES questions. The optimizer changed 522 of 768 regional groups. Peak allocated GPU memory was 9.47 GiB.

English loss fell to 3.7646. Both tests still had 32/64 correct rankings and zero solved pairs. With unequal answer lengths, the live model preferred the more segmented answer in all 16 pairs. That result led to a [short-term recall experiment](SERENA_LEXICAL_RECALL.md) on the saved generation. The baseline remains available without the recall weights.

## Run under WSL from the repository

```sh
source .venv-gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
store=/mnt/d/Skynet-Training
python -m serna.developmental_train \
  --base "$store/serena-school-20261213/class/checkpoint-7152/base" \
  --text "$store/serena-overnight/data" --foundation .serna/foundation-data-001 \
  --output "$store/serena-developmental-repeat" \
  --seconds 1800 --pairs 32 --chunk 96 --groups 4 --sleep-every 128
```

Use a fresh output path. The first trial writes to `D:\Skynet-Training\serena-developmental-7152-20261213\run`. Check `progress.json` for the latest summary and `lessons.jsonl` for training details. To end training early and still save and evaluate, create an empty file named `STOP` in that output directory. The trainer checks it after each update.

`trained.json` marks the end of training. The runner then saves `base/`, releases the model and checks the saved generation identity on reload. `complete.json` contains the before and after comparison. The full cases and actual conversation text are in `before.json` and `after.json`. The child is independent of the source. The process does not save intermediate weights or the main AdamW optimizer for resumption.
