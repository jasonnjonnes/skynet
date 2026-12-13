# Serena | Linking two observations after a restart

**Result.** The experimental writer learned to retrieve a car's owner and then use a learned internal representation to retrieve the location. Each fact can arrive in a separate process. On the standard synthetic test, both kinds of two-read learners recovered every answerable destination across three training seeds. A separately trained, equal-size single-read control recovered none. The original regional revision calculation added no measurable benefit over using the two-read memory alone on that test.

The strongest evidence is for learned associative retrieval under a specified architecture. The implementation permits a second read. It does not discover an arbitrary reasoning algorithm, train the 2.75B core to remember the facts, or show recursive self-improvement.

## A concrete example

I ran the following as three independent Python processes. One received "Helen owns the red car." Another received "Helen parked her car at the airport." The last received only the weight files and the questions. It answered **airport** for the red car, and **unknown** for the unmentioned blue car. The question about the red car used one revision. The question about the blue car used none.

A separate full-network check added two other owners and their cars. It answered airport, chapel, depot and unknown for red, green, blue and white, respectively. The unmodified full-context baseline saw the actual six sentences and answered yard to all four questions. Comparing these paths also changes training and decoding. Only the memory path had specialized supervision for this task.

## What is learned and what is supplied

* A shared neural encoder writes a compact temporary network. Each sentence supplies 960 float32 weights, 3,840 bytes before serialization overhead. Its learned address, next address and token features share one row. The two sets of three rows are independently saved. At recall, every query competes over all six rows on every read. No module receives an ordered list of matching facts, a Python owner lookup, or a label identifying which row contains the answer.
* The encoder builds on frozen Serena token features. The new module has 48,535 learned parameters. Both two-read training variants get final-answer supervision. The joint variant also learns to emit the intermediate person's name. The final-only variant never receives a loss on the name. The comparison uses 360 AdamW updates, 24 groups per update, the same 1,800 training groups, seeds 7, 19 and 41, and a fixed size for all three networks. The read count affects compute.
* The second lookup is an architectural choice. No text from the first output is parsed or passed as a second prompt. The internal address steers another lookup. In the regional path the first result and address enter the last valid position **before** the reasoning loop. The second read uses the address after a revision. The existing tied output layer scores all 1,024 active tokens. The small adapter trained in the [previous experiment](SERENA_MEMORY_TRIALS.md) maps token features into the speech representation. Eleven parallel output positions share the same question prefix. The test does not use answer prefixes.
* The optional decision adapter uses the confidence of the first read and how strongly its next address matches any stored input address. That is an explicit engineered clue. Its training labels measure whether another read actually fixed a wrong decoded answer on separate training examples. At inference the decision has no access to the next values or the answer. This particular experiment permits at most one revision. Only the experimental commands enable the hooks.
* The test has three cars and an absent fourth color. The data generator computes expected answers for supervision and scoring. The writer receives only the observations for its stage. Question IDs and memory matrices are the only per-case inputs during recall. Held-out names and locations were excluded from this training curriculum. Earlier language training may have encountered the real words.

## Restart and intervention checks

Each condition has 64 groups, 192 answerable questions and 64 missing-color questions per seed. The same questions are reused across seeds. These are repeated fits, not independent samples of language. All 16 answers across four counterfactual versions must be right to count a complete group in the four-world check. Each world has identical vocabulary and questions.

| Memory-only test | Final-answer supervision, complete groups /64 | With owner supervision, complete groups /64 |
|---|---|---|
| Familiar sentence form, unseen names and places | 64 / 64 / 64 | 64 / 64 / 64 |
| Invented places | 64 / 64 / 64 | 64 / 64 / 64 |
| New colors | 55 / 58 / 55 | 60 / 51 / 63 |
| Rephrased | 61 / 64 / 55 | 48 / 57 / 48 |
| Reversed sentence structure | 0 / 1 / 0 | 7 / 3 / 0 |
| All four worlds | 64 / 64 / 64 | 64 / 64 / 64 |

Changing ownership alone or parking alone changed the target for all three present colors. Changing both restored the original destinations through different owners. Reordering the observations changed zero standard answers. Removing either half gave zero correct positive answers. Shuffling whole memories gave 24/1,152 positive answers across the six fits.

The final-only networks got zero of 192 positive owner *names* right in each standard test despite retrieving every location. Their internal addresses still carried usable information. For the joint models all 192 owner names were correct. A fair control trained the same network to predict destinations with a single read. It got zero positive answers in every standard and invented-place run. Single-read models with other architectures could behave differently.

## Inside the regional model

For efficient comparisons I cached the frozen core's last normalized states before revision for 48 distinct questions, together with the actual reasoning weights and speech head. Cached states are keyed only by question text and have no episodic facts. I also tested fresh forward passes through the full regional model. Across the direct runs all 132 decoded answers matched the corresponding cached computation.

In the initial experiment the original stop policy took zero revisions on the standard questions. Only the absent colors were answered correctly. Forcing one revision recovered all 48 positive answers per fit on the smaller 16-group panel. Blocking the second read eliminated that gain. Applying exactly the same reads with the native revision computation bypassed also recovered all 48. The newly learned memory system accounts for the success on these examples.

I then replaced only the carried address with the predicted address from the alternate ownership arrangement, keeping the original memory and question. All six fits lost every original positive answer. The output followed the alternative destination in 282/288 cases. This tests whether the model actually uses that intermediate address.

### Learning whether to continue

The follow-up adapted the three joint models for 144 short updates. It mixed directly stated locations and locations requiring an owner lookup in the same bank. The questions were identical regardless of depth. A 49-parameter decision layer then learned from 80 separate training groups for 160 small optimizer steps. Scores below use 64 groups for each of three seeds. Each arm is given the same observations.

| Test | Always one read /768 | Always two reads /768 | Learned decision /768 | Learned, whole groups /192 |
|---|---:|---:|---:|---:|
| Mixed direct and linked | 489 | 468 | 757 | 182 |
| Same questions and answers, opposite depth | 470 | 491 | 756 | 180 |
| Mixed, invented destinations | 488 | 473 | 761 | 185 |
| All answerable questions require two reads | 192 | 756 | 746 | 171 |

The decision layer helps with varying depth, but a fixed second read still wins when the task always needs it. The controller was trained on the synthetic relationship structures it is being asked to distinguish.

### Full-network replay

The full frozen regional model used the adapted seed-7 writer. The larger sweeps above use cached pre-revision states. The smaller real forward passes serve as a check of the actual integration. Scores include four absent-color questions in each 16-question test.

| Condition | Correct/16 | Correct answerable questions/12 |
|---|---:|---:|
| Standard | 16 | 12 |
| Change owners | 15 | 11 |
| Change parking locations | 16 | 12 |
| Change both | 15 | 11 |
| Invented locations | 16 | 12 |
| Mixed direct and linked | 16 | 12 |
| Flip which questions need two reads | 15 | 11 |
| Rephrased | 4 | 0 |

There is a real regression in flexibility after the mixed training. On the rephrased full-network test only the absent colors were correct. Reversed statements also produced no positive hits in the cached post-adaptation panel. These results limit generalization claims. The original model with the full text for comparison scored 0/16 standard and 0/16 mixed, plus 0/4 on the example above.

## Distractors and missing premises

I froze the adaptive models and used a fresh draw of 64 standard groups. Adding three unrelated cars to each memory changed the combined result from 745/768 to 745/768. Adding six more than the original three gave 743/768. The retrieval mechanism searches every row. All the distractors were other short car facts under the same grammar.

Removing ownership information yielded 766/768 correct abstentions. Removing the parking information was much worse. Only 192/768 were correct, all for absent colors. A name could reach the speech head even though the question asked for a location. The original controller treated failure to find another association as a reason to accept the current candidate.

I separately trained a controller that also sees the carried address. Its training examples include missing parking information. The target is still the improvement from taking another step, with no gold labels available at evaluation. On the diagnostic with all parking information missing, correct abstentions rose to 708/768. On a fresh mix of known direct destinations and incomplete chains it got 727/768 right. However, complete standard questions fell from 745/768 to 703/768. These are follow-up experiments on cached regional states. I kept this alternate gate optional in the CPU demo. Add `--check-incomplete` to its question command to use it.

## Interpretation and next experiment

The system has learned a narrow procedure for combining information that survives a process restart. The memory architecture was designed to support an additional read. The tasks were generated with explicit relation structure, the memory controller received supervised training, and the model was allowed at most one revision. The standard test is deliberately narrow. It does not demonstrate spontaneous reasoning in the regional core or open-ended learning.

The next useful test would withhold entire relationship types and varied natural-language phrasings, including unanswerable cases, before fitting the controller. Apply the same held-out examples to the memory alone and the full regional loop. A gain over the two-read memory alone would provide evidence that the native reasoning computation is doing additional work.

## Try a new pair of observations

From the repository in WSL, use the existing environment. The small CPU replay utility accepts the cached question forms, including "Where is the red car?". The cache holds only the original model's question activations. Changing the people, locations or stored weights does not require rebuilding it. Arbitrary question phrasing needs a fresh base forward pass. This is an experimental tool for the car task. Each invocation below is a fresh process.

```bash
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
C="$D/serena-short-trials/clean.safetensors"
B="$D/serena-memory-transfer/regional-answer/bridge.safetensors"
R="$D/serena-two-facts"
T=$(mktemp -d)
demo=(python -m serna.try_two_facts --cache "$C" --run-dir "$R" --bridge "$B")
"${demo[@]}" --write "Helen owns the red car." --output "$T/ownership.safetensors"
"${demo[@]}" --write "Helen parked her car at the airport." --output "$T/parking.safetensors"
"${demo[@]}" --memory "$T/ownership.safetensors" "$T/parking.safetensors" --ask "Where is the red car?" "Where is the blue car?"
```

A memory file contains only the numerical fast weights and an identifier for the writer. The input and output token representations still require the frozen model assets. These are dense representations of short phrases, not a privacy mechanism. Conflicting updates to the same fact have not been validated with this multi-read architecture.

## Reproduce the short comparisons

The first and last full-network steps need CUDA and the existing regional checkpoint. The cached comparisons use the actual reasoner and output weights in float32. Direct passes use mixed precision. All primary trials retain their own output files. Reuse the shell variables above and choose a fresh run directory.

```bash
set -eu
R=$(mktemp -d "$D/two-facts-repeat-XXXXXX")
A=(--cache "$C" --bridge "$B" --drafts "$R/drafts.safetensors")
python -m serna.two_fact_drafts --cache "$C" --output "$R/drafts.safetensors"
python -m serna.two_fact --cache "$C" --output "$R/fit-a"
for phase in ownership parking recall
do
  python -m serna.two_fact_audit "$phase" --cache "$C" --models "$R/fit-a" --output "$R/stores"
done
python -m serna.two_fact_single --cache "$C" --output "$R/single"
python -m serna.two_fact_loop "${A[@]}" --models "$R/fit-a" --store "$R/stores" \
  --names joint-7 final-7 joint-19 final-19 joint-41 final-41 --output "$R/loop.json"
python -m serna.adaptive_facts "${A[@]}" --models "$R/fit-a" --output "$R/adaptive"
for phase in ownership parking
do
  python -m serna.two_fact_live "$phase" "${A[@]}" --models "$R/fit-a" --store "$R/live-state" --adaptive "$R/adaptive"
done
python -m serna.two_fact_live recall "${A[@]}" --models "$R/fit-a" --store "$R/live-state" \
  --adaptive "$R/adaptive" --output "$R/live.json"
python -m serna.two_fact_stress "${A[@]}" --adaptive "$R/adaptive" --output "$R/stress.json"
python -m serna.two_fact_address "${A[@]}" --adaptive "$R/adaptive" --output "$R/address-gate"
SERENA_TOKENIZER="$D/serena-events-30m/trained/tokenizer.json" python -m unittest discover -s tests -q
```

Raw results from this run are under `D:/Skynet-Training/serena-two-facts`. Use `stores/report.json` and `single/report.json` for the reader comparisons, `loop.json` for interventions, `adaptive/report.json` for mixed-depth training, `live.json` for direct model runs, and `stress.json` and `address-gate/report.json` for failure analysis. Existing chat, training defaults and model checkpoints are unchanged.


## Learning new facts without backpropagation

The retention probe uses the full regional checkpoint with the 30-minute language and writer overlay. It compares Serena's built-in fast weights with the existing experimental mixed-7 writer, adaptive decision layer and recall bridge. The experimental system previously received supervised training on car-location tasks. Its decoder uses parallel answer slots, while the native system generates one token at a time. The comparison measures the two complete systems.

For each of six independently sampled groups, two versions of the same experience use the same vocabulary, observation order and questions. The locations change in the direct condition. On the linked problems, half the groups change which person has each vehicle and half change where each person went. Each question has a different correct answer in the paired version. The same six sets of people, colors and invented places are reused across all three tasks.

The writer receives six sentences in shuffled order, without questions, gold spans, rewards or feedback. The test harness supplies event boundaries and invokes the writers. Both run under inference mode. One process saves only the numeric memory tensors. A fresh Python process reloads the model and answers from zero initial state with the selected memory bank. Each query starts fresh. The scorer reads the answer key after prediction. A hit requires the whole generated place name, ignoring capitalization and surrounding whitespace.

| Task | Native memory | Experimental memory | Experimental, all six answers in a pair correct |
| --- | ---: | ---: | ---: |
| Direct car location | 0/36 | 36/36 | 6/6 |
| Car to owner to location | 0/36 | 34/36 | 4/6 |
| Boat to captain to location | 0/36 | 0/36 | 0/6 |

Empty and swapped memory each produced zero correct locations on all three tasks for both systems. For the gray car in the first linked pair, the experimental answer tracked the switch from `halzi` to `basde`. Its two linked car errors were `rembiin` for `rembi` and `geldior` for `geldi`. Both count as misses.

On inspection, 32 of the 36 experimental boat responses began with the correct captain's name as a whole word. The answer was just the name in 16 cases. These are all wrong for a location question. This suggests partial transfer of the first association. It leaves open why the second association failed.

Changing the native memory changed the generated text on 40 of 54 paired comparisons. As an exploratory check, I compared first-token probabilities offline across the two assignments, excluding targets that started with the same token. Matched memory favored the intended start in 24 comparisons, hurt it in 23 and tied in one. There is no clear improvement here.

The swapped control uses the other version's memory. It checks the same six pairs, so it supplies no extra independent samples. The native writer stores eight 128 by 128 matrices per episode. The experimental writer stores one 960-value row per observation. Neither path updates the core or improves the writer's learning rule during this probe.

### Repeat the probe

Run these commands separately in the GPU environment from the repository root. They reuse the existing trained assets and create a new results directory.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/retention-XXXXXX")
args=(--store "$P" --cache "$D/serena-short-trials/clean.safetensors"
      --adaptive "$D/serena-two-facts/adaptive"
      --bridge "$D/serena-memory-transfer/regional-answer/bridge.safetensors")
python -m serna.retention_probe make --store "$P"
python -m serna.retention_probe write "${args[@]}"
python -m serna.retention_probe read "${args[@]}"
python -m serna.retention_probe score --store "$P"
```

The original results are in `D:/Skynet-Training/serena-no-backprop/results.json`. The per-question predictions are in `native.json` and `experimental.json`.
