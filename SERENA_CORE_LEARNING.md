# What survives in Serena's core?

The custom regional learner can now change a forecast that is available on the first observation of a fresh session. The world experiment writes to the existing native prediction network. The text experiment edits the last regional block. Both sets of changes can be loaded together. The original checkpoint and the existing chat configuration are unchanged.

## Results

Two synthetic worlds used the same 2,751,404,360-parameter regional parent and separate draws of one stable law each. Each law had a switch, a parity condition and a two-input conjunction. The task was to predict all twelve bits of a new state. No exam supplied a wiring diagram, task identifier or candidate rules.

| Mean exact accuracy over seeds 584203 and 913717 | Local writer only | Direct replay | Guided without library during study | Guided with library during study |
|---|---:|---:|---:|---:|
| Same rules, unseen inputs, no new examples | 21.35% | 42.71% | 41.67% | 41.67% |
| Same rules, four new examples | 22.14% | 37.76% | 36.72% | 36.72% |
| Same rules, sixteen new examples | 85.94% | 84.38% | 85.94% | 85.94% |
| Two old rules plus one replacement, mean over 4–16 examples | 52.47% | 55.47% | 55.40% | 55.53% |
| Replacement rule alone, same budgets | 70.57% | 70.96% | 70.90% | 71.03% |
| New three-input selector alone, same budgets | 64.26% | 64.06% | 63.87% | 63.80% |
| Familiar conditions moved to other outputs, no examples | 15.63% | 5.47% | 5.47% | 5.73% |

The starting local writer predicts no changes with no examples. The added forecast before training scored 0% exact at that point. Each family contains 192 questions per seed with the same examples across arms. Scores across budgets average the four checkpoints at 4, 8, 12 and 16 examples. Zero-example accuracy on shifted tasks measures interference from the old assumption. Without evidence that the rule changed, these tasks are ambiguous.

The native weights retained useful information. Much of the gain on related tasks came from the unchanged rules. There is little evidence of faster learning of the new component, and no consistent advantage for guidance from the writer or skill library. Two laws from one checkpoint give limited evidence about generalization. The wider [skill study](SERENA_SKILL_CYCLES.md) measures a different ability, retrieving weights with new observations.

An earlier development run on seed 361921 used one replay step per cycle and gave all consistent predictions the same influence. Its guided zero-example score was 15.10% against an 18.75% no-change baseline. All four sleep updates hit their step limit. The subsequent two draws used eight bounded steps per cycle and reduced the influence of low-margin predictions once observations arrived. The new draws and the two changes prevent attributing the difference to either change alone.

### Language

The text trial used 384 observed tokens, then scored 1,024 next-token targets from 32 other documents. All four arms got 502 right. Mean negative log likelihood in nats was 2.368568 for the original, 2.368278 for the writer alone, 2.368188 for local supervised replay and 2.368147 for writer-guided replay. Lower is better. The guided change improved log probability on 24 documents. This is a tiny change with no demonstrated improvement in conversational ability.

The language edit affected 16,384 existing weights in the final block across the language, memory, reasoning and prediction regions. The writer supplied a direction for its own arm. The two supervised arms used a local backward pass on the same observed tokens. In the guided arm, alignment with the writer changed which connections received priority. The test excluded the verifier calibration documents. Overlap with earlier pretraining is unknown.

A fresh process loaded the guided text edit together with the guided world edit from 584203 and no task library. Ordinary full-model speech scoring reproduced 502 correct and 2.368147 nats on the same text. Whole-state accuracy before new observations was 43.75% versus 43.23% with the world edit alone for that seed. This is an integration check on reused exams.

## How it works

1. The encoder runs the regional core on the public alphabet of 4,096 inputs. Before any lessons, it fixes twelve low-energy directions of the native REFLECT forecast. A shared decoder maps these directions to predicted changes. Neither the decoder nor the cached input features contain transition labels. Only the native forecast weights change in the world trial. The decoder is specific to this sensor interface.
2. The live writer, verifier and provisional recall process the observations. With evidence, contradictions weaken the prior for the affected output. The other outputs remain available. Hypothetical inquiry branches and ordinary predictions cannot modify the shared core.
3. A committed lesson supplies observed input/output pairs plus separate practice checks. A small online update uses the observations alone. For sleep, one stream's solution is tested on a different stream's observed inputs. Confidence, slow and live agreement, and checks on half the practice panel adjust its influence. Prior assistance fades with independent success. Up to three earlier batches are rehearsed with the current one. The other half of the checks supplies feedback after the update.
4. An added plasticity policy learns from positive and negative changes in per-output log probability. It uses the existing writer and verifier's signals, and dampens changes to previously useful directions. The original writer and verifier are fixed in this study. The update direction is computed by ridge regression on the existing predictor's hidden activations. It is a programmed learning rule. Neither the basis nor the policy receives exam scores.
5. Each lesson permits a maximum change of 0.00025 per weight online and 0.002 per replay step. These limits apply per step. Changes accumulate. The existing projection has 196,608 values, and the requested change lies in twelve output directions. Separate speech and world files are exact core edits, applied once when opening the model.
6. At assessment the trainer undoes each edit and reopens it from disk. The new stream has no skill library, rehearsal history, prior observations or trained plasticity policy. The local writer can still learn from the exam's designated support examples. The initial score precedes even those. Each four-cycle study uses 1,536 observed transitions and 768 practice checks. The 1,600 exam inputs are disjoint from all of them. All arms have the same study budget. Direct replay fits observed outcomes, while the guided arms also use feedback for component selection and credit.

## Running and reopening

Use the repository's WSL environment and a new output directory. The two independent world runs use seeds 584203 and 913717. The optional text study is independent of the world seed.

```sh
base=/mnt/d/Skynet-Training
.venv-gpu/bin/python -m serna.concept_trial "$base/serena-advisory" "$base/core-reproduction" \
  --continuation "$base/serena-skill-cycles-742921/selective" \
  --seed 584203 --cycles 4 --batch 12 --streams 8 --language
```

The saved trial folders are under `D:\Skynet-Training\serena-core-<seed>`. Read `world/baseline.json` and `world/comparison.json` for curves and paired gains. The text study is in `serena-core-361921/language-core`, and `serena-core-584203/joint-check.json` contains the combined check.

```python
from pathlib import Path
from serna.concept_trial import open_consolidated, save_consolidated

base = Path("/mnt/d/Skynet-Training")
parent = base / "serena-advisory"
continuation = base / "serena-skill-cycles-742921/selective"
branch = base / "serena-core-584203/world/guided"
speech = base / "serena-core-361921/language-core"
with open_consolidated(parent, branch, continuation=continuation, language=speech) as (net, table):
    state = net.empty(1)
    # net.predict(state, signed_queries, table) uses the native prior.
    # net.encoder.system.model is the underlying regional language model.
```

For further world training use `resume=True` and call `net.learn_experience(table, x, observed, checks, outcomes)` on completed independent lessons, then `save_consolidated(net, new_folder)` before leaving the context. The practice file contains training examples and the plasticity policy. Only training loads it. Speech changes remain a separate optional argument on reopen. Use coherent lessons for a stable environment. The existing mixed-world trainer can continue to train the writer across incompatible laws without imposing them all as one permanent prediction.
