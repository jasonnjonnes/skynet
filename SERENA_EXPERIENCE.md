# Learning from an answer and learning from an update

The new experimental path separates two questions. How confident was Serena when she answered? Did the change her writer made afterward help on later experiences? An initially wrong answer can lead to a useful change. This experiment keeps the source checkpoint and chat defaults unchanged.

## How a regional session works

Start with a frozen verified model and call `model.verified_learner(vocabulary).experience_session(checker, space, domain)`. The [session](serna/experience_session.py) defaults to provisional learning. The prior opt-in `plastic_session` and `verified_update` retain their immediate acceptance rules.

1. Read a prompt using `make_reader(..., capture_draft=True)`. Pass the answer logits, input activity and optionally the corresponding earlier draft probabilities to `predict`. The [monitor](serna/metacognition.py) uses raw confidence, margin, entropy, domain reliability, draft stability, and how each region resembles past successes and failures. It learns a logistic adjustment only from externally checked outcomes. Pending attempts are keyed by ticket so feedback can arrive out of order.
2. Call `correct(ticket, feedback, lesson)` with the trusted checker configured by the application. Unsupported claims leave the ticket unresolved. The signed answer signal equals the observed success (0 or 1) minus the forecast recorded before feedback. Confirmations rehearse the association. Corrections use the verified target, including when the original guess was confident. The amount of adaptation also depends on the activity of individual input groups at answer time. Protected regions remain untouched. The formulas are experimental choices.
3. The original edit verifier still produces an advisory vote. Immediate mode uses that vote. Accumulate mode keeps all finite proposals with the original learning rates. Provisional mode uses the signed feedback and eligibility rates and lets changes build across experiences. This comparison varies both rates and selection policy.
4. Call `sleep(probes)` after a short window. Each [probe batch](serna/experience_sleep.py) includes new practice questions and checks of existing abilities. The code first reproduces every memory field exactly. It then flips one write decision per replay with later sensory codes, rates and decisions held fixed. The difference measures that intervention under the recorded feedback stream. It cannot model how an alternate choice would have changed subsequent experience.
5. Critic targets come from delayed differences in log loss. A private copy of the writer also receives gradients through the complete replay, the frozen last regional block and the readout. The objective weights fast and reset memory 60/40 and penalizes retention loss. Online writes require no backpropagation. The original study isolated one window on losing an established answer in both fast and reset evaluations. No promotion was made in that study.

### Current provisional review

The [developmental review](serna/development.py) now allows temporary losses. Each sleep rechecks the starting memory against that window's practice probes. The default review covers three consecutive windows. Its score combines normalized differences in learning efficiency (30%), transfer (25%), retention (20%), recovery (15%) and compute savings (10%). A positive score allows consideration for independent promotion. Until then, provisional learning can continue. The separate [promotion checks](SERENA_PLASTICITY.md) still require positive net gains, verified experience, confidence and prior skills to evaluate.

The native session has no independent efficiency or compute control and leaves both contributions at zero. Transfer uses the change in the geometric mean of correct-answer probabilities weighted 60/40 across fast and reset memory on new practice probes. Retention penalizes the fraction of initially established answers lost under both memories. Recovery rewards the fraction of established answers that were lost on the previous check and are now correct in both states. The session reports delayed window credit separately from the counterfactual per-edit targets used to train its private writer.

When at least 10% of established answers are lost in both memory states on each of three consecutive checks, the session isolates those windows and restores the active memory, private writer and learned keys from before the decline. This threshold and the score weights are pilot choices. The main limitation is that a tiny retention panel can make even a small number of repeated misses look severe. The comparison modes retain their original behavior.

The session keeps compact numeric traces until review. Use short windows since exact single-edit comparisons grow quadratically with window length. `reset()` clears temporary memory and pending work while retaining session calibration and its writer. A brand-new session starts from the native writer unless explicitly supplied a trained copy. The caller owns probe independence, identity of examples across sessions, and any persistence.

## Large circuit worlds

Each set has 72 worlds, 4,096 possible states and 24 controls per world. For each button the writer observed 16 transitions, grouped by four. It predicted all 12 bits for each of 128 other configurations. Exact accuracy requires every bit to match. The [trial](serna/circuit_experience_trial.py) locks predictions after 4, 8, 12 and 16 observations and after clearing fast weights and traces. A separate [scorer](serna/circuit_experience_score.py) regenerates the correct states. Each of three writer seeds and four conditions has equal weight. Intervals resample worlds within families, conditional on the chosen seeds.

These are structured sensor predictions using the 6,715-parameter writer and separate matrices per button. The 2.75B regional language model runs in the reading study below. The two paths use the same writer architecture and different representations. The world learner has no text prompt, map of the circuit, rule label or exam answers.

The original 72 worlds (offset 3000) reproduced all 5,308,416 stored final predictions in the two historical control arms. Immediate verification averaged 57.91%, accumulation 52.84% and provisional updates 55.94%. Provisional updates improved clean performance but were vulnerable to bursts of bad readings.

### Fresh worlds at offset 9000

| Policy | Clean | 5% noise | Rule changes | Noise burst | Overall | Slow only |
|---|---:|---:|---:|---:|---:|---:|
| Immediate verifier | 78.27% | 52.09% | 39.41% | 62.87% | 58.16% | 59.41% |
| Keep everything | 80.24% | 53.81% | 39.56% | 39.24% | 53.21% | 54.62% |
| Provisional | 80.87% | 58.05% | 40.32% | 45.46% | 56.17% | 57.74% |
| Provisional with random teacher visits | 80.87% | 65.27% | 40.32% | 56.90% | 60.84% | 62.33% |
| Provisional with uncertainty-guided visits | 80.87% | 65.47% | 40.32% | 57.37% | 61.01% | 62.49% |
| After sleep with shuffled credit | 81.23% | 67.34% | 39.14% | 56.53% | 61.06% | 61.67% |
| After sleep with delayed credit | 81.22% | 67.32% | 39.14% | 56.52% | 61.05% | 61.65% |
| After sleep plus uncertainty-guided visits | 81.22% | 72.76% | 39.14% | 67.36% | 65.12% | 65.64% |

The [field teacher](serna/circuit_experience.py) supplies one trustworthy repeat measurement per block, four per button. Selection happens after forecasting all four outcomes and before revealing observations. Only that support measurement can be replaced. During rule changes a repeat uses the rule at the original time. No teacher can reveal a future change. Unassisted conditions have fewer resources. The random teacher has an identical repeat budget.

The [sleep comparison](serna/circuit_sleep.py) used 32 independent practice batches of 16 episodes per seed, with no test worlds. Each copy received the same final task loss and update budget. The shuffled copy received another episode's critic target at each position. The writer's delayed credit was measured by skipping a four-observation transaction and replaying subsequent experience. Across seeds the delayed treatment had 5,107 beneficial and 1,037 harmful marginal outcomes in practice.

- Sleep plus teacher visits improved over immediate verification by 6.96 percentage points (paired 95% interval 6.55 to 7.39). Of held-out predictions missed after four experiences, 63.13% were right after 16. Of those initially right, 25.13% became wrong. The held-out questions received no corrections.
- Teacher measurements added 4.07 points to the sleep-trained learner. The benefit came from noisy conditions. Uncertainty-based selection beat random selection by just 0.17 points on the original writer.
- Delayed critic credit trailed shuffled credit by 0.014 points (interval −0.020 to −0.008). This is a tiny difference in the wrong direction. The result supports extra training and access to evidence. It provides no evidence that assigning each edit its own delayed credit improves the optimizer. The follow-up comparisons are exploratory.

### Does better confidence help?

The first per-button reliability bins made the probability estimates worse. A second [confidence head](serna/circuit_confidence.py) learned from 48 batches of 32 separately generated practice episodes. It uses pre-feedback scores, agreement, previous evidence and prior reliability. It has no identifiers, corruption flags or answer keys at prediction time. The evaluation used another 72 worlds (offset 12000), with the original writer. A lower Brier score means less squared probability error.

| Condition | Raw bit Brier | Monitor bit Brier | Final whole state |
|---|---:|---:|---:|
| Original monitor | 0.1610 | 0.1868 | 55.76% |
| Learned head | 0.1614 | 0.0666 | 55.66% |
| Original monitor and teacher | 0.1577 | 0.1836 | 60.68% |
| Learned head and teacher | 0.1582 | 0.0653 | 60.56% |

The simulator independently scored forecasts against true support outcomes after the episode. Better prediction of individual bit reliability did not translate into more correct complete states. A useful next test is whether Serena can predict which repeat measurement will improve later performance, especially on a newly changed rule.

## Reading in the worlds

The [library](serna/circuit_library.py) is reachable when the upper four sensor bits are off. `StudyWorld(number)` keeps the ordinary buttons. Use `topics()`, `read(topic)`, `exercise(topic)` and `submit(answer)` to access the desk. Feedback remains bound to the original exercise even after moving. The study scheduled visits at reachable support configurations. Serena did not navigate to a book by herself.

The frozen regional model read short pages about copying one bit, addition modulo two and binary multiplication. Its teacher used 12 checked exercises in four separate practice worlds. Each correction had four observations. The exam used two different phrasings and 216 questions across 72 test worlds. The language branch had no circuit tables and its results did not control the field teacher. The [staged reader](serna/staged_reader.py) streams the frozen layers, caches only prompt activations, then recomputes the editable last layer, reasoning loop and token predictions. Its logits were compared with the ordinary forward pass on a tiny model.

Serena chose 1 on every binary question with no page, a relevant page, an unrelated page, direct corrections, and after loading only the temporary slow matrices in a new session. She got 90/216 (41.67%). Always choosing 0 would score 126/216 (58.33%). No rule comprehension or useful transfer from text was demonstrated.

In a follow-up, the teacher included a worked explanation in two of the four practice observations after grading each response. The same full model repeated all conditions on the same questions. The worked-example branch again picked 1 on every question, both immediately and after restoring only the slow matrices. For example, on the first practice switch Serena chose 1 with 98.7% estimated confidence when the sensor was 0. The teacher explained the copy rule and the recorded signal was −0.987. Producing the error signal worked. Correcting the underlying behavior remains an open problem.

These sessions used the default projection basis. The separate name-association smoke check exercised the fitted functional groups. The staged reader groups prompts by length, so changing the set of cached prompts can slightly change floating-point probabilities. All eight original conditions had the same choices in the ten-condition follow-up.

## Reproduce locally

Use the existing WSL environment from the repository. The commands below use a new directory and leave the source models unchanged.

```bash
set -e
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
P=$(mktemp -d "$D/experience-XXXXXX")
S="$D/serena-subconscious"
V="$D/serena-verifier"
for offset in 3000 9000 12000
do
    if [ "$offset" = 9000 ]
    then
        python -m serna.circuit_sleep --source "$S" --store "$P" --steps 32
    fi
    if [ "$offset" = 12000 ]
    then
        python -m serna.circuit_confidence --source "$S" --store "$P"
    fi
    python -m serna.circuit_experience_trial --source "$S" --verifier "$V" --store "$P" --offset "$offset"
    python -m serna.circuit_experience_score --store "$P" --offset "$offset"
done
python -m serna.circuit_experience_score --store "$P" --offset 9000 --comparisons
python -m serna.circuit_library --checkpoint "$V/regional-verified" --store "$P/library" --staged
python -m unittest discover -s tests
```

The local run outputs are in `D:/Skynet-Training/serena-experience-worlds`, `serena-experience-library` and `serena-experience-worked`. A separate name-association smoke run in `serena-experience-language` was stopped after its four practice sleep windows and one control. Its partial scores were excluded from the comparisons.
