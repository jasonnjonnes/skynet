# Learning from memory write outcomes

The experimental controller improved which evidence it trusted after a change. It started stronger when a familiar pattern returned. The experiment found no acceleration in how much it learned from subsequent feedback. The existing chat model and training defaults are unchanged.

## What the controller learns

The 2.75B regional checkpoint and its existing 30-minute overlay produced a 768-value subconscious state for each observed triple, immediately before the native write gate. Each triple starts from a fresh state. The existing experimental relation writer separately produces an activity vector of length 64 and a candidate change to the transfer coefficient of a memory row.

The new controller has 832 adjustable weights. It scores two candidates with their normalized activity and centered subconscious features and selects one. The initial tie picks the first in a uniformly randomized order. Its feedback is the fraction of six questions answered correctly with that write. The controller gets no answer text, counterfactual score, time of the change, reliability label or task ID. The evaluator caches generated answers for both possible writes and the comparison conditions, then reveals only the selected scalar during practice. The two alternatives can yield identical answers.

The update is a programmed local prediction-error rule with a step size of 0.65 and weight retention of 0.95. Each update adjusts the value predicted for the chosen features toward the observed reward scaled to the range from -1 to 1. No gradients or optimizer were used. These weights control selection in this experiment. Neither the core nor the existing subconscious network was retrained.

## Unannounced change

Each of 16 independent streams had 32 practice rules followed by eight held-out rules. Every rule used a fresh invented phrase. One of four activities was misleading, and a different activity took its place at a random point between task indices 13 and 19. In eight streams the misleading activity always gave the opposite evidence. In the other eight, its error rate was 85%, while the other three had a 5% error rate. Two activity vocabularies were used. Examples within each task were shuffled.

The model sees three facts per candidate. Test questions involve new entities in two counterfactual worlds with three questions apiece. Half the target rules require withholding the property. The experiment feeds the selected memory to the existing regional reasoning loop and the previously trained optional decision layer. It caches fresh question-only drafts and runs the reasoning step and speech head for each distinct memory. The final choices were made in a new process with the saved controller weights and no feedback. Only the evaluator accesses the held-out answer key.

| Method | Accuracy on 128 unseen rules |
| --- | ---: |
| Equal weighting of the two current observations | 76.5% |
| Combined controller frozen after 12 practice tasks, before the change | 72.7% |
| Combined controller with rewards shuffled across streams | 77.3% |
| Subconscious state alone | 89.1% |
| Activity-specific moving average of outcomes | 89.8% |
| Combined controller with feedback throughout practice | 91.4% |
| Activity vector alone | 93.0% |
| Earlier consensus method with a rolling history of four examples per past task | 95.7% |

The combined controller scored 117/128 whole rules (702/768 questions), including 93.8% for positive answers and 89.1% for correct abstentions. It scored 96.9% on deterministic streams and 85.9% with random errors. The advantage over the frozen controller was 18.8 percentage points. An exploratory paired bootstrap over the 16 streams gave a 95% interval from +8.6 to +31.3 points. Against the activity-only version it scored 1.6 points lower (interval from -3.9 to 0.0). There is no measured advantage from the extra state features here.

The consensus method watches four observations from each past task and has no answer-based reward. The new controller observes two and gets one scalar reward. These are different information budgets. All methods score on the same questions. The three memory fits reuse the same 16 streams. They are averaged within streams and do not triple the sample size.

## Returning to an earlier pattern

In the original sequence, combined accuracy was 98.4% in the four trials before the change, 75.0% in the next four, and 93.8% in trials 9 through 12 after the change. The frozen controller scored 76.6% in that last window.

A follow-up used only practice tasks. Each replay alternates two reliability patterns, A, B, A, B, over four six-task segments. No task repeats within a replay. Four orderings place the same sets of B tasks at the first and second visits across independent replays. All start with a blank controller. The controller receives no phase indication.

| Combined controller accuracy | First visit to B | Return to B |
| --- | ---: | ---: |
| First task, before feedback on this visit | 76.6% | 90.6% |
| First two tasks | 72.7% | 84.4% |
| All six tasks | 81.5% | 88.0% |

The increase is already present on entry. Relative to that entry score, the next five tasks averaged +5.9 points on the first visit and -3.1 points on the return. A simple moving average also reached 90.6% on entry to the second visit. Higher starting accuracy leaves less room for improvement. Extra practice and familiarity both differ between visits. This exploratory replay does not establish a change to the learning algorithm or faster learning on genuinely new task families.

A useful next test would hold activity identity constant while changing reliability based on surrounding context. This would remove the simple activity-based shortcut and test whether the subconscious features contribute useful information.

## Reproduction

From the repository root in the existing WSL GPU environment, use a new directory and run the stages as separate processes.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/feedback-repeat-XXXXXX")
args=(--store "$P" --cache "$D/serena-short-trials/clean.safetensors"
      --adaptive "$D/serena-two-facts/adaptive" --fits "$D/serena-transfer/blind"
      --bridge "$D/serena-memory-transfer/regional-answer/bridge.safetensors")
for stage in prepare capture encode decode rewards practice test report
do
    python -m serna.feedback_trial "$stage" "${args[@]}"
done
python -m serna.feedback_replay --store "$P"
python -m unittest discover -s tests -p 'test_feedback*.py'
```

The run directory is `D:/Skynet-Training/serena-feedback-trial`. The main artifacts are `report.json`, `recovery-detail.json`, `policies.safetensors`, `test-choices.json` and `test-answers.json`.
