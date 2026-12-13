# Does a copper wire inherit a property of copper?

The old experimental memory returned "Copper" to "What does the wire conduct?" even when the stated property changed. Its full regional run got 0/6 on the first paired material scenarios and 6/6 on a familiar car control. The built-in writer got 0/6 on each. This motivated an optional relation-aware memory experiment. It leaves the chat path and existing checkpoints alone.

## What went into the model

* The first wire session supplied three facts including "Copper conducts electricity." A separate process wrote three object facts including "A wire is made of copper." Both files contain numerical memory rows. A fresh reader saw questions and the stored weights, with no passage, options, gold prefixes or answer key. A separate scoring stage used the key. A fictional second world changed copper's stated property to light and rotated the other two outcomes.
* Harder examples shuffle nine facts, splitting them over two observation processes. Three objects each have a material with two properties. The same question recurs in a paired world with the same words and a different binding. Pairs alternate changing the object-to-material mapping and changing which property value is assigned. The benchmark assumes stated properties carry over to objects made of that material. The game uses fictional assignments. Inferring a property in a real system would require checking whether it carries over.
* We trained three small 18,137-parameter encoders on a fictional delegation game with labels for word roles and transferable links. The training set was generated from 1,800 groups per seed. A separate synthetic matching loss teaches when to abstain. The relation module uses fixed word and character-trigram addresses, a single word per role, the existing mixed writer's output codes and its abstention representation. It scores the entire active token vocabulary over 11 parallel output positions. The problem is structured so a successful answer can be copied from a stored property. No answer needs to be invented.
* On the first run, changing nouns changed whether a relationship looked transferable. The second version hides identities appearing fewer than 100 times in the synthetic training text from the role classifier. Distinct names remain available to the memory itself. This fixed noun dependence but introduced a measurable failure on unseen phrases with identical grammar.
* The last experiment started with those same trained weights and added an observation stage without gradients. It saw 216 shuffled synthetic statements about gathering, ordering, painting and collecting. A hand-designed comparison looks for two entities with a relationship and a shared action, then estimates how often their outcomes agree. The encoder infers the roles. A stored vector represents the intervening words and a scalar records agreement. Similarity thresholds and the rule for transferring that rate are programmed. Only the transfer coefficient can change through this mechanism. It cannot add an answer token or change core parameters.
* In the reversed control, observed results cycle between unrelated entities so that the same words now support the opposite conclusion. The new phrases "is tavled by" and "is wexled by" occur in the examples. At test time the same phrases connect different fictional objects, materials and properties. This tests reuse of a learned association across tasks. It does not test learning the meaning of a word without any examples.

## Results and limitations

First-pass memory alone got 31/48, 41/48 and 28/48 on the material questions across seeds 7, 19 and 41. All missed the wire. With the names hidden, two seeds got 144/144 on a larger fresh material sample and 0/144 on its matching "independent of" control. That exposed a syntax shortcut. The larger material sample was reused for the final comparison. The invented relationship panel was added for the final run.

The following scores are identical for the three trained seeds in the final experiment. Each seed saw the same questions. On the material and invented panels a perfect paired score requires all six predictions for a scenario and its alternate version. Negative panels test abstention, so an empty bank can pass them trivially.

| Test | Two reads | Native stop decision | Reversed prior evidence, memory only |
| --- | ---: | ---: | ---: |
| Original material pair | 6/6 | 0/6 | 0/6 |
| Harder material pairs | 48/48 | 0/48 | 0/48 |
| Larger material sample | 144/144 | 0/144 | 0/144 |
| Invented entities | 48/48 | 0/48 | 0/48 |
| Link described as independent | 144/144 | 144/144 | 0/144 |
| New relationship that carries a property | 96/96 | 0/96 | 0/96 |
| New relationship that blocks transfer | 96/96 | 96/96 | 0/96 |
| Mixed missing property and complete questions | 48/48 | 0/48 | 16/48 |
| Mixed proximity and composition | 48/48 | 16/48 | 0/48 |
| Passive wording | 0/48 | 0/48 | 0/48 |
| Shipping task | 0/48 | 0/48 | 0/48 |
| Previous car task | 0/6 | 0/6 | 0/6 |

For the larger material sample all 24 pairs were perfect with two reads. Empty memory, swapped facts, and stopping after one retrieval each yielded 0/144. Each training seed got all six original answers right in a live forward pass with a forced review. The broader panels reused actual question-only drafts from the 2.75B model and reran its reasoning loop and speech head under the different conditions. The memory-only reader and the version skipping the regional review generated identical answers to the two-read regional version across every panel. The result comes from the new memory mechanism. The core parameters did not learn these facts.

### Can the model choose the second read?

The regional stop decision on its own answered "copper" in both wire worlds. I separately connected the already trained car-task decision layer without fitting it to these examples. It sees address overlap and confidence. With one optional revision, all three versions answered "electricity" in the original wire case and "light" after the premise changed. The live results and question-only draft runs agreed. The learned decision layer reproduced the two-read scores above except on the mixed missing-property panel. It got the 32 complete questions right and failed all 16 requiring abstention there. It also took a second step on all six direct questions such as "What does copper conduct?" This provides no evidence that it knows exactly how many steps are necessary.

This measures transfer of an observed association under repeated wording. The comparison rule and the two-read structure were designed in advance, and the examples provide unusually clean evidence. The same phrase always has the same behavior within the game, even though real properties can depend on the object, context and exceptions. The model still fails more varied language and lost the old car skill in this experimental path. A stronger follow-up would mix direct and indirect queries, change the phrasing of the relationships, and require a property to carry over only in some contexts. Keep the current chat model and its specialised car reader unchanged until those regressions are addressed.

## Reproducing the comparison

Use the existing GPU environment from the repository root in WSL. The small baseline fixtures and previously trained models are local experiment assets. Write to new folders. The two independent writers never open the question or answer files.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/transfer-repeat-XXXXXX")
common=(--cache "$D/serena-short-trials/clean.safetensors" --adaptive "$D/serena-two-facts/adaptive")
args=(--baseline "$D/serena-wire-baseline" --bridge "$D/serena-memory-transfer/regional-answer/bridge.safetensors")
python -m serna.transfer_memory "${common[@]}" --store "$P/initial"
python -m serna.transfer_memory "${common[@]}" --store "$P/blind" --blind
for run in initial blind experience
do
  mkdir -p "$P/$run"
  opts=(--store "$P/$run" "${common[@]}" "${args[@]}")
  if [ "$run" != initial ]; then opts+=(--blind); fi
  if [ "$run" = experience ]; then opts+=(--experience --fits "$P/blind"); fi
  python -m serna.transfer_trial prepare "${opts[@]}"
  if [ "$run" = experience ]; then python -m serna.transfer_trial learn "${opts[@]}"; fi
  for stage in write0 write1 recall regional score
  do
    python -m serna.transfer_trial "$stage" "${opts[@]}"
  done
  if [ "$run" = experience ]; then
    python -m serna.transfer_trial adaptive "${opts[@]}"
    python -m serna.transfer_trial score-adaptive "${opts[@]}"
  fi
done
```

The original output folders are `D:/Skynet-Training/serena-transfer`, its `blind` subfolder and its `experience` subfolder. Each has raw predictions in `reader.json`, `regional.json` and `live.json` plus counts in `scores.json`. The final decision experiment adds `adaptive-scores.json` and its live, depth and prediction files. The separate unchanged baseline used `serna.retention_probe` with the six supplied scenarios under `D:/Skynet-Training/serena-wire-baseline`.
