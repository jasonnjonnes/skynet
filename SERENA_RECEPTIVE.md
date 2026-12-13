# Serena and multi-turn comprehension

Can Serena follow an event across several messages and change her interpretation when only the participants switch places? The test measures relative preferences for continuations independently of whether she chooses to speak.

## What runs in Studio

`RegionalChat.listen` and `RegionalChat.complete` share the same observations, per-token writer feedback, neural verifier, recalled speech edits and final decision. Studio then honors the action and may generate text. The receptive classroom stops at the decision. The `associative=False` comparison preserves the historical final-token path.

1. Causal windows forecast the user's next tokens as before. Only after the last token arrives does the final MESSAGE event receive an address for the complete message. The address combines the last prefix representation with the mean of the evolving prefix representations. This captures order across chunk boundaries and distinguishes repeated phrases even when all neighboring token pairs occur equally often. The resulting cue is a learned projection of those features. There are no hand-coded roles, topic IDs or noun dictionaries in the model.
2. The regional input reads the existing fast matrices using that cue. The initial reasoning draft queries them again using the draft and message together. Each further revision issues an updated query. The normal learned exit still determines the number of revisions. The read is bounded and contributes zero for an empty bank.
3. The native shared writer uses the observed subconscious state, the cue and (when connected) fired group signals to update one fast matrix. The neural write gate controls its strength. Other matrices remain available to retrieval. Selection uses the existing slot rule. Different addresses can share a matrix and still interfere.
4. Each chat retains its native recurrent state, fast matrices, speech adjustments and verifier history through the existing snapshot format. A new chat starts with empty native fast matrices. The turn records used in school are transient. They contain tensors and are never added to the prompt or the durable speech library. Studio's existing text history remains separate.

These changes give the model a mechanism for learning relationships. A different key for two messages alone cannot establish semantic recall.

## What runs in language school

Each ordinary block still contains 16 linear text lessons and the lexical sleep objective. It now also includes two independent, matched histories. They share a question and an intervening event, update or distraction. Their first statements reverse the relevant participants. Each history retains its own state throughout. Standard continuation and passage examples remain independent. The new tests cover participant roles, reference, ownership, correction, inference, prediction, spatial relationships and event order.

- The teacher records the first completed message write. One branch keeps it. An isolated second branch omits just that matrix change. Both keep the earlier token-window writes, recurrent activity, speech edits and verifier state. Both process all subsequent messages again. Neither is shown the answer before its decision. This intervention measures the contribution of one write, including downstream effects. It never rolls back the live model.
- The grader compares mean log probabilities of the answer and a foil on separate disposable speech branches. Each option has a leading space and no end token. Only previously supplied pieces are visible when predicting the next piece. The full active speech vocabulary competes at every prediction. The exam never offers choices in a prompt. It skips free generation and any optional REFLECT tick. Actions still influence subsequent native state.
- During practice, the difference between the two branches' answer margins teaches the writer's gain estimate. A local contrastive loss compares the recorded drafts' recall of the two answer embeddings using the same support proposal. It holds the intervening matrix changes fixed for differentiation. The full branch comparison is measured independently. The training gradient is an approximation, with no backpropagation through the sequence of regional blocks. The metaplastic writer treats observed value targets as detached. The memory value projection also learns on the query side.
- Sleep updates the shared writer, native memory key, value, readout and gate. The action policy, embeddings and action monitor learn separately from a soft teaching preference based on the answer margin. A favorable margin favors answering and uncertainty can favor asking or reflecting. Centering the action gradient across the pair removes the common incentive to always ask. This is an experimental teaching choice. There is no forced response and no negative reward for silence.
- Both histories are assessed before any parameter update. After sleep the teacher makes sequential local corrections using saved causal speech features. These update the tied token table, one rotating regional projection and active GLUs per history. The neural verifier learns token confidence on the two corrections. Layers rotate across topic cycles. The speech curriculum never sends test labels to sleep.
- The school saves the existing writer optimizer and the next pair index. Native memory and action optimizers are local to each sleep. All persistent weights use the existing core checkpoint format.

## Reproduce the short comparison

Run from the repository under WSL. This comparison uses only the new lessons. The regular school interleaves them with general text learning.

```sh
source .venv-gpu/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
store=/mnt/d/Skynet-Training
python -m serna.receptive_trial \
  --base "$store/serena-school-20261213/class/checkpoint-7152/base" \
  --output "$store/serena-receptive-repeat" --pairs 8 --lessons 8 --seed 7
```

Use a fresh output directory. The trial checks that each reversal preserves the multiset of token IDs before running. The two untrained paths read the same checkpoint, then the updated path practices on separate names and templates, and faces the same held-out panel with fresh histories. The default writes reports only. Add `--save-child` to save an independent generation without activating it.

**Scoring.** Accuracy counts individual histories where the correct continuation outranks its foil. Solved requires both histories in the pair to rank correctly. Ordering measures whether the preference moves in the right direction, even when the preferred answer stays the same. Erasing both stories leaves exactly the same question. The grader scores it once and reverses the labels, so a zero shift follows by construction. Eight pairs exercise each topic once. At least 32 pairs are needed to balance both variants and question polarities in every topic. These are synthetic diagnostic results, with no claim of fluency, durable knowledge of the people in the stories, or recursive self-improvement.

## Checkpoint 7152 diagnostic

The Dec 13 pilot used the 2,760,010,320-parameter core and its 8,612,675-parameter shared writer from generation `8bf696a96d35`. All trials loaded the source read-only. No practiced generation was promoted. The final report directory is `D:\Skynet-Training\serena-receptive-7152-20261213\bindings`. It contains the plan, original, associative and practiced exams, per-pair sleep and correction logs, and summary. Diagnostic files prefixed with `bindings-` sit one directory above it.

Three issues surfaced in development.

- The eight conversational probes had two different final-event addresses, one per punctuation mark. The final path produced eight addresses in four slots. The other recurrent and speech memories remained available in both cases.
- Matching the words alone left different subword counts in some pairs. The revised data gives every participant a shared whitespace boundary. A tokenizer audit of 4,096 cases per split found no token-multiset mismatch. Summing only adjacent features also collapsed four of eight test pairs. Pooling the prefix trajectory yielded different native keys on 32 pairs per split, including all eight evaluated pairs.
- The first teaching preference encouraged ASK on all 16 questions after practice. The updated rule removes the common gradient from the paired action examples.

The final comparison used seed 7. Practice included 16 stories across eight training pairs, comprising 685 observed and teacher-answer tokens. The active base pointer and source checkpoint were unchanged.

| Path | Correct rankings | Both stories correct | Preference moved toward the correct answer | WAIT / ASK |
| --- | ---: | ---: | ---: | ---: |
| Original | 8/16 | 0/8 | 2/8 | 6 / 10 |
| Associative | 8/16 | 0/8 | 4/8 | 10 / 6 |
| Associative after practice | 8/16 | 0/8 | 4/8 | 10 / 6 |

In all three conditions, seven pairs kept the same preferred answer as the question with both facts removed. For example, the practiced model preferred Lou as the person rescued regardless of whether Ida or Lou was the rescuer. It chose WAIT in both cases. A separate eight-message conversation with a 12-token reply limit produced five empty turns and three incoherent replies. It failed to identify Milo.

The earlier write improved the later answer margin on six training histories and hurt it on ten. Average signed gain was −0.00265 nats per answer token. All 16 training questions used the initial draft recall and exited before an extra revision. The writer, memory projections, action heads, verifier and local core weights changed during practice. The changes yielded no measurable accuracy gain.

The small panel was inspected during implementation. It is held out of parameter updates but has informed design choices. A confirmatory experiment should use fresh scenarios, a full counterbalanced panel and multiple seeds.
