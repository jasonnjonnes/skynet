# When should Serena trust an observation?

The experimental memory controller learned which of two conflicting reports to trust from the activity and the lamp state. It kept that association across a process restart. A simple word-pair counter matched its perfect score on the familiar descriptions. Changing what the words referred to exposed a shortcut.

This is an opt-in experiment. It leaves Serena's regional checkpoint and normal chat behavior unchanged.

## The task

Two reports describe the same invented relationship. One supports applying a property across that relationship. The other contradicts that inference. Each report comes with a situation such as one of these.

- "The red lamp is on. The blue lamp is off."
- "The red lamp is off. The blue lamp is on."

Both descriptions have identical word counts and identical counts of adjacent words within sentences. For two randomly chosen activities in each stream the red lamp signals the reliable report. For the other two the blue lamp does. The choice is fixed across practice and test within a stream. Reversing only the lamps should reverse which report is selected.

There were 16 independent practice streams, each with 32 practice and 32 held-out tasks. Each split balanced the four activities, whether the property transfers, the first color mentioned and which lamp was on for the first report. All 1,024 tasks used fresh invented relations. The 512 held-out tasks involved **familiar activities and four familiar cue descriptions**. Each had six questions across two versions of the facts. The three previously trained memory readers (seeds 7, 19 and 41) and all wording variants reused the same cases.

## What learned and what saw the answers

1. The frozen 2.75B regional Serena model processed the situation and then the report. We recorded its state at both points and repeated with the situations exchanged. The existing experimental memory and answer pipeline generated possible responses in advance so all policies could be scored on identical responses.
2. The practice grader used answer keys to compute accuracy for each possible choice. The controller received only the fraction correct on the six questions for the report it actually selected. It received no keys, correct report index, rejected score or stream rules. This is informative supervised feedback from a synthetic environment.
3. The new controller learns a matrix relating the activity to the difference between two situation vectors. A local update uses the error in predicting the chosen outcome, with step size 0.65 and decay 0.95. No backpropagation runs in this experiment. We explicitly supplied the interaction between the activity and the situation.
4. A fresh process loaded the saved controller and made frozen choices without feedback. A separate scoring stage used the test keys. This tests persistence of the controller on cached representations. It doesn't establish that Serena can learn these relations in ordinary chat.

The sentence feature called `binding` uses Serena's token embeddings and observation projection. It adds projected vectors within a sentence, squares the sum element by element and adds the results across sentences. The square preserves interactions between words in the same sentence. This feature is hand-designed. A separate baseline simply counts unordered word pairs within each sentence.

## Results on the 512 held-out tasks

| Policy or representation | Answer accuracy | Correct report in both versions after swapping the lamps |
| --- | ---: | ---: |
| Previous additive controller after the report | 47.46% | 1.17% |
| Activity alone | 50.00% | 0.00% |
| Word counts or within-sentence adjacent counts | 50.00% | 0.00% |
| Native subconscious state when the situation arrived, crossed with activity | 50.00% | 50.00% |
| Native state after the report, crossed with activity | 48.83% | 0.98% |
| Memory address before consolidation, crossed with activity | 99.22% | 99.22% |
| Sentence interactions with Serena's projection | 100% | 100% |
| Sentence interactions with a random projection | 100% | 100% |
| Unordered word pairs | 100% | 100% |
| Literal description lookup | 100% | 100% |

The swap column requires getting the original choice and the reversed choice right. The memory address result fell to 57.81% when "lamp" changed to "light" and 0% when the sentence structure changed. The sentence interaction method passed all four initial rewrites, including "lit" and "dark". That success motivated a broader challenge.

## Does the wording matter?

We tested 20 additional pairs of descriptions after the initial experiment. These are 20 wording comparisons on the same tasks. The random control repeated practice with 32 random projection tables and reader seed 7.

| Wording group | Pairs | Sentence interaction accuracy | Word-pair accuracy | Random projection selection accuracy |
| --- | ---: | ---: | ---: | ---: |
| Retained "on" and "off" | 4 | 100% | 100% | 100% |
| New descriptions such as "glowing" and "out" | 12 | 50% | 50% | 52.86% |
| Reversed meaning through negation | 4 | 0% | 0% | 0% |

The sentence interaction method got six of the twelve new descriptions completely right and six completely wrong. The result is consistent with exploiting the wording.

## Can two examples teach a correction?

We kept the practice budget fixed at 32 per stream. Sixteen plain examples trained the original selection rule. The other sixteen trained a small correction based on changes in shared word counts. We gave the correction the ability to preserve or reverse the ranking. It had to learn which words predicted a reversal from its chosen score.

Each of eight modifiers appeared twice per stream on two activities. We evaluated it on the other two activities in a different sentence structure, for 256 cases per modifier per reader. The invented words had randomized meanings in each stream. Cases overlap between modifiers.

| Text using "not" or "no longer" | Before correction | After correction |
| --- | ---: | ---: |
| "It is not true that the red lamp is off." | 0% | 100% |
| "A label reads 'not'. The red lamp is on." | 100% | 0% |

Across all eight modifiers the corrected controller scored 100% when the modifier applied to the lamp. On unrelated labels it scored 100% for "now" and "still", 0% for "not" and "no longer", and 50% across the four invented words. A word-count correction has no way to tell which statement a word modifies.

**What this establishes.** A small policy can use feedback across activities and retain its learned associations on restart. This experiment supplies the representations and the update rule. It gives no evidence that the core spontaneously discovered negation, improved its own learning algorithm or became a faster learner. A stronger test would vary which statement is negated while holding all words fixed and require success on both relevant and irrelevant uses in unseen constructions.

## Reproduce

Run from the repository root in Bash under WSL with the GPU environment active and the existing training artifacts on D:. A new output directory protects earlier results.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/context-repeat-XXXXXX")
C="$D/serena-short-trials/clean.safetensors"
args=(--store "$P" --cache "$C" --adaptive "$D/serena-two-facts/adaptive"
      --bridge "$D/serena-memory-transfer/regional-answer/bridge.safetensors"
      --fits "$D/serena-transfer/blind")
for stage in prepare capture encode decode rewards practice test report
do
    python -m serna.context_trial "$stage" "${args[@]}"
done
for stage in predict score
do
    python -m serna.context_wording "$stage" --store "$P" --cache "$C"
done
for stage in prepare practice test score
do
    python -m serna.context_modifier "$stage" --store "$P" --cache "$C"
done
```

The original run is in `D:/Skynet-Training/serena-context/`. See `report.json`, `phrase-results.json`, `modifier-results.json` and `complete-context-tests.log`. Modifier scores are ordered as base, then corrected. The full software suite passed 151 tests.
