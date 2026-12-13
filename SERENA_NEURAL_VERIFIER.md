# Serena's neural confidence verifier

The [world learner](serna/world_learner.py) uses a [recurrent verifier](serna/neural_verifier.py) to estimate how much trust to place in each answer and how useful a proposed update may be. It can strengthen or soften the writer's response within a positive range. It cannot reject, undo or approve an edit. The independent checks for invalid tensors and sustained impairment still operate at the experiment level.

## What reaches the writer

1. **Before the outcome**, the verifier reads the actual fast and slow predictions, including the concept bank, observed evidence, its own recurrent state and the previous six regional summaries. It predicts answer confidence per output and three estimates per candidate reading. It has no access to the outcome, practice probes, answer keys or the hidden rule. Its inputs arrive from the existing regional architecture. They do not guarantee that individual regions specialize.
2. **When the outcome arrives**, the signed error is observed correctness minus the recorded confidence. A wrong answer predicted at 95% gives −0.95. A correct answer predicted at 30% gives +0.70. This signal reaches the regional core. With noisy observations the signal can be wrong. Verified grades are reserved for training when available.
3. **After a provisional update**, a trainable copy of the original neural edit verifier processes 64 measurements of the writer's proposed matrices and their behavior on the observed examples. Its four continuous outputs, the writer's own expected gain, signed errors and regional activity inform a recurrent update. This produces three predictions about the write. The old accept/reject function is never called. The resulting multiplier is between 0.72 and 1 before regional adjustment. The final world multiplier stays between 0.60 and 1. The sign and direction of the proposed change belong to the writer.
4. **At the next choice**, predicted learning potential, uncertainty and familiarity make a small adjustment to the learned inquiry scores. The adjustment preserves the mean score over the offered candidates. Uncertainty alone earns no bonus. The writer and inquiry policy continue learning from measured outcomes.
5. **During sleep**, each verifier prediction is scored against later practice evidence. Gradients train the verifier through its sequence of hidden states. The verifier and writer have separate gradient paths, clipping budgets and learning rates. The verifier can affect the writer through the recorded experience and detached guidance. It cannot improve its training score by changing what the writer predicts through the gradient.

## What the seven predictions mean

The world trainer uses 32 separate practice probes per row. [Labels](serna/verifier_targets.py) describe outcomes after the entire observation block. A block can contain a single choice or four simultaneous readings. Familiarity and uncertainty are operational proxies.

| Prediction | Training target |
|---|---|
| Answer confidence | Whether the chosen output bit matched the clean simulator result. Random distractors use the actual random observation. |
| Familiarity | Largest proportion of matching input bits with any earlier observation in this task. |
| Uncertainty | Fraction of nearby probe questions answered incorrectly before the update. |
| Learning potential | Fraction of nearby probes that went from wrong to right. |
| Update benefit | Whether total exact probe accuracy rose. |
| Retention risk | Fraction of previously correct slow-memory answers lost. |
| Consolidation value | Whether exact accuracy from slow memory alone rose. |

The nearest eighth of probe inputs by Hamming distance defines the local neighborhood, including ties. The slow-memory check reads with zero context. It measures immediate availability after a reset. It cannot establish long-term durability. The verifier learns to anticipate the outcome of a block without seeing its future grades. This does not assign causal responsibility to individual neurons or certify factual truth.

## What persists

The verifier's weights belong to the saved world learner. Each new task starts with empty recurrent state. Simulated alternatives copy the state and cannot update their parent. [Loading](serna/verifier_checkpoint.py) tolerates an old archive that predates the entire verifier. In that case it initializes the extra recurrent layers deterministically and inherits the original edit head. Partially missing or incompatible weights are errors. To reuse calibrated weights from an independent run, pass its standalone file with `--verifier`. The original regional checkpoint and default chat settings stay unchanged.

The [text pilot](serna/continual_language.py) runs confidence forecasts before revealing the next token and consults the same verifier on the proposed memory change. It evaluates the proposal using the previously observed prefix. The verifier stays frozen in this transfer test. The language writer still uses the 576 temporary adapter coefficients. The statistical monitor and old immediate-veto path remain available in separate historical experiments.

## Full checkpoint pilot

We restored the seed-7 learner and all twelve generations of regional changes. Both verifier sizes inherited the earlier neural edit judge and the same fitted binary confidence head. Each trained for 32 updates with 24 episodes per update. Only the verifier trained. Both saw the same fixed sequence of 16 readings per episode. Actions were held fixed to isolate calibration, so this pilot does not measure curiosity.

An independent 96 episodes provided 18,432 bit forecasts and 3,072 whole-state probes. The Brier score is the mean squared error of the probability assigned to a correct bit prediction. Lower is better.

| Verifier | Brier before sleep | Brier after sleep | Exact probe accuracy before | Exact probe accuracy after |
|---|---:|---:|---:|---:|
| 147,708 parameters | 0.08278 | 0.08244 | 59.38% | 59.02% |
| 10,145,916 parameters | 0.08335 | 0.08171 | 59.31% | 59.11% |

Raw model confidence had a Brier score of 0.13273 on the full verifier's final stream. The full verifier averaged 85.82% confidence and 86.19% of bit predictions were correct. Write multipliers ranged from 0.837 to 0.948 before regional adjustment. The difference between the verifier sizes was small on this seed. Neither showed an increase in exact probe accuracy after calibration.

| Other forecast | Full verifier mean squared error before | After |
|---|---:|---:|
| Familiarity | 0.0812 | 0.0366 |
| Uncertainty | 0.1394 | 0.0701 |
| Learning potential | 0.1364 | 0.0505 |
| Update benefit | 0.2514 | 0.2315 |
| Retention risk | 0.1737 | 0.0799 |
| Consolidation value | 0.2464 | 0.2312 |

### Predicting a token

The original transfer check reused the binary answer head for 512 token predictions. Confidence averaged 68.74% and accuracy was 37.11%. The resulting Brier score of 0.4323 was much worse than the raw token probability at 0.1554. Predicting a bit and choosing one token from the active vocabulary have different probability scales.

The [speech calibration step](serna/verifier_speech.py) adds a 1,377-parameter neural output to the same recurrent verifier. It learns a correction to the top token's log odds. It starts at the model's original probability. Training uses 32 new documents and the evaluation uses another 32. Both exclude the first pilot's documents and windows. Each document contributes 32 predictions. After one pass collecting practice outcomes, only the token output trains on those saved features. The new evaluation starts with fresh recurrent state and empty memory. It receives the next token only after recording confidence.

After 96 updates to that output, the 10,147,293-parameter verifier estimated 47.02% confidence on 1,024 new token predictions. Serena got 46.78% right. The verifier's Brier score was 0.13363 and the raw speech model scored 0.13591 on those same predictions. The small gain needs replication. The earlier 512-token pilot used different documents, so its error cannot serve as a paired baseline. These measurements concern the reliability of confidence estimates. They provide no evidence that the verifier improves language acquisition. The other six outputs have only received circuit supervision so far.

## Running the calibration check

In WSL from the project directory, use the saved 12-cycle learner, the prior neural answer estimator and a new output folder.

```bash
set -e
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
R="$D/verifier-$(date +%s)"
python -m serna.verifier_trial --source "$D/serena-continual-six" \
    --confidence "$D/serena-experience-worlds/confidence.safetensors" \
    --store "$R" --language
python -m serna.verifier_trial --source "$D/serena-continual-six" \
    --speech-from "$R/verifier-1280.safetensors" --store "$R-speech"
python -m unittest discover -s tests
```

To use both trained outputs in another joint training experiment, supply `--verifier "$R-speech/verifier.safetensors"` to `python -m serna.continual_trial` along with a fresh `--store` and `--policies "$D/serena-inquiry-value"`. This starts from the joint learners and ranked policies specified by that trial. The original size comparison is in `D:\Skynet-Training\serena-neural-verifier`. The new language check and combined learner are in `D:\Skynet-Training\serena-advisory`. Re-running with current code includes the separate token output, initially at zero correction. The initial binary-to-text failure is recorded in the older run's `language.json`.
