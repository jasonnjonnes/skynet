# Is Serena learning new rules faster?

In this small benchmark, carrying the current relation memory across 16 prior tasks made **zero difference** to how fast Serena learned a new rule. Remembering a previously seen rule worked on all 384 questions. These are separate findings.

## What was compared

Each of 64 new rules used its own invented phrase. For example, one phrase could carry a property from material to object while a different one required an "unknown" answer. Half the rules allowed transfer. Every task had two counterfactual worlds with the same words, three questions per world, competing properties and new entities. The same task appeared in every comparison. Averaging the three trained encoders (seeds 7, 19, 41) does not triple the number of independent tasks.

An example consists of three observations. One links two entities. The other two describe the result of the same activity for each entity. The writer extracts whether those results agree, without seeing evaluation answers. It gets only the first 0, 1, 2, 4 or 8 examples. The test scenarios use other entities and ask about different properties. The clean version has consistent observations. In the noisy version, one of four activities always gives opposite evidence. Each appears twice in shuffled order. The misleading activity varies across eight blocks, each with its own 16 practice tasks and eight new tasks.

* **Reset** starts with the trained experimental writer and an empty evidence bank.
* **Prior practice** restores the evidence bank after 4 or 16 unrelated rules. A control shuffles stored agreement rates. No previous relation reached the writer's 0.95 matching threshold on the new rules. The three conditions produced the same transfer coefficients and decoded answers as reset at every tested budget.
* **Recall** restores evidence for the same phrase learned from eight different clean examples. This tests retention without new examples.
* **Reliability experiment** adds a separate, programmed comparison. It uses the writer's predicted activity vectors to group observations. For each activity, it estimates how often its evidence agrees with the majority on prior tasks, adding one prior count each for agreement and disagreement. It uses those estimates to weight the new observations. No correct task labels enter this calculation. The rule assumes the majority is informative and reliability carries across tasks. Serena did not invent this method.
* **Controls for reliability** break the correspondence between past activity vectors and outcomes, or use the previous block's history so that the misleading activity changes. The latter was added after the first comparison. All original data and question drafts were reused.

## Accuracy on noisy tasks

All figures are exact whole-answer accuracy, including correct abstentions. Each budget has 384 responses per seed. The table averages over the same three fits and task sets.

| System | 0 examples | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Reset, 4 prior rules or 16 prior rules | 50.0% | 71.9% | 79.5% | 90.5% | 100% |
| Added reliability weighting, 4 or 16 prior rules | 50.0% | 71.9% | 98.4% | 100% | 100% |
| Shuffled activity history | 50.0% | 71.9% | 79.3% | 90.1% | 100% |
| Reliability weighting when the misleading activity changed | 50.0% | 71.9% | 77.1% | 80.6% | 94.9% |

At two examples, the current writer got 290, 308 and 318 answers right by seed. The separate comparison got 378/384 for all three (63/64 completely correct paired tasks, 186/192 positive answers and 192/192 correct abstentions). It reached 90% sustained accuracy at two examples, versus four with the current writer. Sixteen practice tasks produced the same accuracy as four. On clean tasks, one example was enough for 100% across every condition, leaving no room to measure further speedup.

The reliability comparison helped when a consistent pattern carried across tasks. When that pattern changed, relying on stale experience hurt accuracy. At four examples the shifted case averaged 80.6%, below reset's 90.5%. The original predictions were identical when rerunning the comparison with that extra control. The next useful test would be whether the system can detect such shifts and reduce its reliance on old evidence without a task-specific signal.

The result is limited to a synthetic relationship family and a designed source of noise. It shows that the benchmark can measure a learned reliability signal. It provides no evidence that Serena's current subconscious improved its update method, or that the separate reference algorithm keeps improving with more practice.

## Scope and reproduction

This tests the existing relation writer and car-trained adaptive decision layer in the regional experiment. The full 2.75B model produced question-only drafts. A separate reader restored numerical memory and ran the actual frozen regional reasoning loop, optional second read and speech head. Identical memory inputs for the same task reused the same deterministic forward pass. Only the scoring process opened the key for evaluation. No backpropagation or optimizer was used in the experiment. The original model and chat defaults were left unchanged.

Use the local GPU environment in WSL, from the repository root. These commands create a fresh output folder. Each stage runs in a separate process.

```bash
set -eu
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/learning-curve-XXXXXX")
args=(--store "$P" --cache "$D/serena-short-trials/clean.safetensors"
      --adaptive "$D/serena-two-facts/adaptive" --fits "$D/serena-transfer/blind"
      --bridge "$D/serena-memory-transfer/regional-answer/bridge.safetensors")
for stage in prepare capture practice apply read score
do
    python -m serna.learning_curve "$stage" "${args[@]}"
done
```

Full results and per-task predictions are in `D:/Skynet-Training/serena-learning-curve/stress/scores.json` and `predictions.json`. The original comparison before the shift check is in the parent folder.
