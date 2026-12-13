# Can Serena's subconscious beat a lookup table?

**It beats exact retrieval and nearest-neighbor transfer on unfamiliar configurations. A table that learns small rules still wins.** Across 72 worlds Serena predicted every bit of the next state correctly 80.5% of the time after 16 observations per button. Exact lookup scored 29.0%, nearest neighbor 46.4% and learned two-input tables 94.7%.

The [earlier experiment](SERENA_WORLDS.md) reached 98.74% after seeing every transition. Here the learner saw 384 of 98,304 possible transitions per world. Every graded starting configuration was new. These scores answer different questions.

## What changed

[Subconscious](serna/subconscious.py) is a 6,715-parameter neural optimizer shared across many connections. Its parameter count stays fixed when the memory matrix grows. It can control either structured predictions or reversible adapters in the regional model. The old experiment remains available as a control. This implementation is opt-in and leaves the chat model and core checkpoint intact.

1. The observer compares the actual outcome with the predictions of the fast and consolidated weights. A recurrent state per output carries evidence forward.
2. The writer proposes a direction and magnitude separately for every connection. The same small network processes each connection. Fixed features include cues, their correlations with outcomes, recent traces and current weights.
3. A learned protection score limits replacement and decay of previously useful connections.
4. A learned consolidation gate selects how much of each change to retain. Opportunities to consolidate occur every four observations. A reset retains only the slow weight matrix.
5. A critic estimates whether the update will help. Its output modulates the size of a write. It can attenuate a write, and has no authority to certify it as correct.
6. During [sleep training](serna/subconscious_sleep.py), the optimizer receives credit for predictions on separate practice queries, including a comparison with skipping the latest update. The loss rewards fast and consolidated accuracy and penalizes damaging changes. A separate validation check restores both the optimizer network and its AdamW state after a failed cycle.

The live writer uses no backpropagation. Sleep uses backpropagation through a sequence of writes. The learning schedule, memory addresses, observation features, guard and training objective are programmed. This is supervised training of a learning strategy. It does not establish autonomous recursive self-improvement or an independent neural verifier.

## Did practice improve the learner?

For each seed (7, 19, 41), 20 cycles each attempted 50 updates with batches of 16 small tasks. Each task had 6 to 8 binary devices, 16 observations and 12 separate practice queries. The training distribution included unconditional changes, signed one-bit conditions and signed parity rules, with some noisy observations and rule replacements. The three runs accepted 14, 13 and 10 cycles respectively. The reported final checkpoint always follows the last attempted cycle.

On independent small tasks, clean accuracy was already essentially 100% at step 100. After a hidden rule replacement it improved from 38.7% to 60.7% at step 1,000. With 5% noise it fell from 86.7% to 83.2%. Disabling the recurrent strategy at evaluation reduced accuracy after a replacement from 60.7% to 50.8%. Disabling protection reduced noisy accuracy from 83.2% to 74.2%. Replacing learned consolidation with a fixed half-step improved noisy recall from 85.2% to 92.4% but cut recall after replacement from 61.9% to 49.5%. These are interventions at evaluation time. Some components may behave differently if retrained.

## How the large test works

The [environment](serna/circuit_world.py) has 4,096 configurations of 12 binary devices and 24 buttons. Each button can toggle two or three devices, depending on other devices' prior values. In each of 24 worlds per family, new random hidden rules use one switch, parity of two switches, or a particular combination of two switches. That last condition, a signed conjunction, was absent from sleep training.

Every method receives the same observed transitions, organized by button. The neural learner uses one memory matrix per button and sees a constant, each device value and all pairwise products. The signed rule and regression controls use the same features. The local table tries all possible input pairs for each output and learns four outcomes by voting from the observations. This gives it a strong assumption about the size of each rule. It receives no correct choice of inputs. The experiment tests learning from structured data with useful features already supplied. It does not test extracting those features from a conversation or selecting actions autonomously.

The [exam](serna/circuit_exam.py) saves decisions before [grading](serna/circuit_score.py). No test targets or true intermediate steps enter the predictor. Each world contributes 128 unseen states per action, 221,184 predictions in total per method and budget. Initial states are held out across all buttons, so exact lookup always misses and falls back to copying the current state. All 12 bits must match. The plan fixed the primary comparison at 16 observations per button before the large exam.

| Predictor | 4 | 8 | 16 | 32 | 16 with 5% noise | 16 with rule change |
|---|---:|---:|---:|---:|---:|---:|
| Copy / exact lookup | 29.0% | 29.0% | 29.0% | 29.0% | 29.0% | 29.0% |
| Majority effect | 28.1% | 28.6% | 29.4% | 29.7% | 29.0% | 28.9% |
| Nearest neighbor | 34.5% | 40.1% | 46.4% | 53.0% | 32.5% | 30.3% |
| Ridge regression | 19.0% | 24.3% | 32.4% | 48.7% | 13.7% | 15.7% |
| Signed rule votes | 24.7% | 61.4% | 82.7% | 84.6% | 67.6% | 21.7% |
| Learned two-input table | 32.7% | 59.2% | 94.7% | 99.9% | 40.2% | 23.6% |
| Untrained writer | 14.8% | 16.3% | 18.4% | 20.6% | 12.8% | 12.1% |
| Writer after 100 attempts | 22.4% | 47.0% | 78.9% | 81.5% | 50.2% | 25.9% |
| Writer after 1,000 attempts | 22.8% | 52.3% | 80.5% | 80.4% | 53.2% | 37.5% |
| Consolidated weights alone | 23.1% | 53.5% | 81.1% | 80.9% | 56.5% | 38.2% |

The three final active writers scored 80.19%, 80.80% and 80.63%. After averaging over these seeds, a paired bootstrap resampled worlds within family 10,000 times. The 95% intervals for differences in percentage points were +51.08 to +51.95 against exact lookup, +33.72 to +34.54 against nearest neighbor, -14.78 to -13.48 against the local table and +1.42 to +1.84 against step 100. They describe variation across these worlds conditional on the three training runs.

When at least one bit actually changed, the active learner got the entire state right 76.0% of the time. On 29,392 neighboring pairs where a single changed input required different edits, it got both right 70.7% of the time. Nearest neighbor scored 16.7% and the local table 92.3% on these pairs.

## Where the learner failed

| Rule family | Serena, 16 observations | Local table, 16 | Serena, 30 actions | Local table, 30 actions |
|---|---:|---:|---:|---:|
| One switch | 99.8% | 98.5% | 85.4% | 100% |
| Signed parity | 99.6% | 98.0% | 84.5% | 100% |
| Unseen conjunction | 42.3% | 87.6% | 0.03% | 95.7% |

On the unfamiliar conjunctions even copying the input reached 49.1% and nearest neighbor reached 56.8%. This is the clearest weakness. Matching a familiar pattern transfers well. Inferring a new combination of conditions remains difficult.

For rollouts, each predictor first observed 32 examples per button, then followed 6,912 fixed sequences using its own predicted states. The final active learner got 80.7%, 69.5%, 62.9%, 59.6% and 56.6% of the endpoints exactly right after 1, 3, 10, 20 and 30 actions. At 30 actions the earlier checkpoint scored 62.1% and the local table 98.6%. Final results varied from 43.2% to 65.6% across training seeds. Endpoint accuracy allows earlier errors that later cancel.

**Follow-up on rule changes.** In the planned test the rule changed after eight examples. A [follow-up](serna/circuit_recency.py) found that a table keeping only the last eight examples scored 60.8%, well above Serena's 37.5%. That window happened to exactly match the change. We then generated another 72 worlds where each button changed independently after 4 to 12 examples, without revealing the switch time. The recent-only table still won 46.4% to 39.8%. On stable rules in these new worlds Serena reached 80.4%, the recent-only table 59.3% and the full table 94.9%. The next test should measure whether the learner can decide when to keep older evidence and when to discard it, compared with controls that adapt their window.

## What persisted

The [restart check](serna/circuit_restart.py) wrote the consolidated matrices and separate query inputs after 16 clean observations per button. A fresh process loaded only these matrices and the inputs, including their fixed button ordering. It used the shared feature function and a linear prediction. A third process compared the decisions and scored them. All 663,552 decisions across three seeds matched the original consolidated predictions exactly, with 81.1% accuracy. No observation history, recurrent state, fast weights or test answers were loaded by the new predictor. This tests saved task-specific weights.

## Separate test on the 2.75B regional checkpoint

[RegionalLearner](serna/subconscious_regional.py) applies the same writer through small reversible matrices in the last block of Serena's six regions. Each matrix has 8 outputs and 12 inputs in fixed orthonormal bases. After observing the real next token, the writer receives a projection of the error between the observed and predicted token embeddings. The language test used the 30-minute trained overlay and restricted both prediction and feedback to the tokenizer's 1,024 active tokens. An earlier exploratory run included unused vocabulary rows and is superseded.

After four observations of each of 15 isolated associations, a reworded prompt increased the intended first token's probability in 14 of 15 cases per seed compared with the unedited core. Mean reduction in negative log likelihood was 0.0068 nats, versus -0.0004 for shifted labels. The target was the top prediction in **zero** cases. Removing the edits restored original logits exactly and core parameter versions were unchanged. This tested first-token priming with separate memories. It provides no evidence of fluent recall, multiple facts coexisting in one memory or autonomous language learning.

## Reproduce

Run from the repository in the existing PyTorch environment. Use a fresh directory for each repetition. The language probe also requires the local base checkpoint, cached tokenizer and previous regional experiment assets. The structured experiments can run independently of that probe.

```bash
set -e
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/subconscious-repeat-XXXXXX")
for seed in 7 19 41
do
    python -m serna.subconscious_sleep --store "$P" --seed "$seed"
done
python -m serna.subconscious_check --store "$P"
python -m serna.circuit_exam --store "$P"
python -m serna.circuit_score --store "$P"
python -m serna.circuit_recency --store "$P"
for stage in write read grade
do
    python -m serna.circuit_restart "$stage" --store "$P"
done
python -m serna.subconscious_probe --store "$P" --seeds 7 19 41 \
    --cache "$D/serena-short-trials/clean.safetensors" \
    --adaptive "$D/serena-two-facts/adaptive"
python -m unittest discover -s tests
```

The original plan, writer checkpoints, decisions and reports are in `D:/Skynet-Training/serena-subconscious/`. See `plan.md`, `sleep-*.json`, `small-*.json`, `circuit-report.json`, `recency.json`, `restart.json` and `regional-active-vocab.json`.
