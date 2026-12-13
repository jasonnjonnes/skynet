# Can Serena learn which words belong together?

We added an optional neural reader that learns to associate a question with a report from the regional model's token states. It receives no word IDs, exact matches, clause boundaries, entity markers or hand-selected windows. It learns from feedback on synthetic choices. It has no effect on chat, the regional checkpoint or the earlier experiments.

## What learned

The reader has 180,386 trainable parameters. Each question and report begins as an independent speech event in the frozen 2.75B custom model. The reader compares all query and report tokens using a shared trainable similarity function and a cosine residual. Two recurrent scans in opposite directions let the value at a token depend on earlier and later words. An attention-weighted sum gives one scalar per report. Swapping the question leaves both reports' states untouched.

**Offline training used backpropagation.** Each training episode has two decisions under the same hidden, randomly chosen reliability rule. We randomize which report appears first and which one is tried. The first decision's scalar reward updates a temporary weight. The loss trains the reader to use that weight to predict the reward of the second choice in another situation. This is a simple form of meta-training. The update formula itself is programmed. The reader learns what features to present to it.

Each fit used 384 AdamW steps with 32 two-decision episodes per step, resampled from 96 panels of eight cases. There are eight sentence patterns and 16 possible colors. In some panels the query names a location. Multiple panels reuse the same reports with different questions. A binary reward on two opposing choices reveals which choice was correct. There is no additional feedback about a word's role or position.

**Adaptation used no backpropagation.** After fitting, a separate process updated activity-specific weights with the [previous experiment's](SERENA_SCOPE.md) 32 scored choices per stream. Only the reported outcome for each selected side enters the update. We saved weights at 0, 4, 8, 16 and 32 experiences. A fresh process scored the exam using the saved weights and no feedback. We ran both candidate orders. A separate grader mapped choices to the cached consequences of the original 512 held-out tasks. Those earlier answers were either all six correct or all six wrong per report. This measures selection, not new free-form answer generation.

## Results across three initializations

Each column averages the same cases for seeds 7, 19 and 41. The old sets are regression tests. The new forms were held out during practice. The matched and reference rows use identical reports. Only the question changes between those two rows.

| Sentence set | Regional token states | Static Serena embeddings | Random token codes | Query removed | Shuffled training feedback | Previous word pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous six forms | 89.6% | 93.8% | 87.5% | 72.2% | 50.7% | 95.9% |
| Previous eight forms | 94.3% | 100% | 93.8% | 74.0% | 50.0% | 96.9% |
| Six new complex forms | 79.9% | 83.3% | 66.7% | 75.0% | 49.3% | 66.7% |
| Six matched forms queried by color | 84.0% | 81.9% | 75.0% | 75.0% | 50.7% | 66.7% |
| The same six queried by description | 88.2% | 90.3% | 82.6% | 75.0% | 50.7% | 66.7% |

The previous word-pair method was adapted to multiword questions by averaging words appearing exactly once in each report. The static and random controls use the same learned network and budget. The random token table is fixed within each seed. The learned reader received more training than the previous hand-built baseline. No result isolates architecture alone across the two experiments.

### Does changing the question change the decision?

A reader can reach 75% by ignoring the question. Half the case pairs need the same answer for either query. On the other half, the same answer always earns one success out of two. The stricter metric requires **both** answers correct on pairs that must change.

| Set | Earlier controller on pooled subconscious state | New reader on regional states | New reader with query removed |
| --- | ---: | ---: | ---: |
| Previous six forms | 0% | 83.3% | 0% |
| Previous eight forms | 0% | 91.7% | 0% |
| New complex forms | Not run | 27.8% | 0% |
| Matched forms queried by color | Not run | 44.4% | 0% |
| Queried by description | Not run | 55.6% | 0% |

The neural reader handled the location example, but failed every required switch on the "former" and "latter" example in the first new set. Seeds scored 83.3%, 79.2% and 77.1% overall on that set. Static inputs often matched or exceeded contextual states. The reader learned useful associations, but the regional reasoning loop has no demonstrated advantage here.

### How quickly did the reader adapt?

| Feedback events per stream | 0 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regional states, new complex forms | 50.0% | 69.6% | 78.0% | 79.9% | 79.9% |
| Regional states, queried by description | 50.0% | 75.1% | 85.8% | 88.2% | 88.2% |
| Previous word pairs, queried by description | 50.0% | 52.0% | 57.0% | 64.1% | 66.7% |

These are feedback counts after substantial offline training. The figures do not measure how quickly a model would acquire English from scratch. The independent wording sample is small. Counts of cached tasks, questions and reader fits should not be multiplied together to estimate generalization.

## Live transfer without cached answers

We loaded the regional model again and processed 153 distinct raw texts in fresh speech states. The online reader started with its offline weights and an empty scalar reliability estimate. It received one score on the report it chose in a lamp example. No additional gradients, prior report outcomes, activity labels or test feedback were available. Each test gives two reports with the same words. Asking about the other object always requires switching reports.

These results average three trained readers and four alternative single feedback examples for each. Each row reuses 16 pairs of questions across these repeats. The conditions cover four objects and two literal polarities, with order varied. The question-free control scored exactly 50% and never got both questions right.

| Transfer after a single lamp outcome | Individual choices | Both questions right |
| --- | ---: | ---: |
| On/off applied to a fan, heater, radio or screen | 100% | 100% |
| The same objects with a longer gap before their state | 84.4% | 70.8% |
| State reported by room, question names the room | 97.9% | 95.8% |
| Same reports, question identifies the device instead | 53.1% | 8.3% |
| Open/closed applied to a door, gate, box or cabinet | 63.5% | 60.4% |

For example, the reports can agree that the east heater is in the garage and the west heater in the studio, then disagree about which room's heater is on. Asking about the garage is much easier than asking about the east heater. This comparison uses identical report text.

A separate calibration with one door outcome scored 66.7% on the open/closed task, with 63.5% of pairs fully correct. The effect varies with both vocabulary and calibration. The reader's fast update adjusts a single reliability weight. It cannot create arbitrary new concepts in the underlying model.

**Takeaway.** The learned reader can transfer an association across some changes in objects and phrasing. Its weak performance when it must link two statements points to a specific next test. Randomize which room each device occupies and independently vary which room's device is on. Require the reader to follow both changes while keeping the question fixed. This experiment does not demonstrate general comprehension or recursive self-improvement.

## Reproduce

Run in Bash under WSL from the repository root with the GPU environment active. The existing regional checkpoint and the original [context](SERENA_CONTEXT.md) and [scope](SERENA_SCOPE.md) artifacts are needed. Separate Python invocations preserve the process boundaries. A new directory protects previous results.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/neural-scope-XXXXXX")
core=(--store "$P" --cache "$D/serena-short-trials/clean.safetensors"
      --adaptive "$D/serena-two-facts/adaptive")
trial=(--store "$P" --source "$D/serena-context" --scope "$D/serena-scope")
python -m serna.scope_experience practice "${core[@]}"
python -m serna.neural_scope fit "${trial[@]}"
python -m serna.neural_scope calibrate "${trial[@]}"
python -m serna.scope_experience exam "${core[@]}"
python -m serna.neural_scope test "${trial[@]}"
python -m serna.neural_scope score "${trial[@]}"
python -m serna.association_transfer "${core[@]}"
python -m unittest discover -s tests
```

The run is stored in `D:/Skynet-Training/serena-neural-scope/`. The learned parameters are in `readers.safetensors` and the stream-specific weights are in `calibrated.safetensors`. See `report.json` for all budgets and reader scores, `live.json` for the raw transfer results, and `complete-neural-tests.log` for the 177 passing software tests.

The optional `OnlineAssociation.from_run(directory, seed=7)` interface takes the run directory as a Python Path. Its `read(model, tokenizer, rows)` method accepts a loaded regional model, its tokenizer and a list of (question, report A, report B) triples. It returns choices and signed scores. A new instance starts uncalibrated and breaks ties by selecting A. Calling `feedback(score, choice, reward)` updates one scalar reliability estimate with the outcome of that choice. Its weights and estimate can be saved and restored using the module's state dictionary. Use a separate instance for each independent reliability rule.
