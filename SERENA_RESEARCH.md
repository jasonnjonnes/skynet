# Serena | Testing whether experience changes behavior

**Keep the current checkpoint and continue small runs.** The main regional network failed to show a reliable benefit from the correct feedback signal. A separate memory experiment did yield a repeatable improvement on a narrow task.

* With unfamiliar people and changing facts, the original narrow curriculum plus delta writes solved all four questions in **9.2%** of held-out events. Varying names during training raised that to **70.0%**. Additive writes on the varied curriculum reached **55.6%**. Each number averages three runs over the same 192 events.
* Restoring a weight matrix after a restart preserved the associations. The reader still failed on all unfamiliar destinations. The procedure works inside a limited vocabulary and sentence structure.
* The next decision is whether a comparable memory mechanism improves Serena's own generated replies on genuinely different material. Current results do not warrant a larger training budget.

## What failed in the previous run

The regional training objective compared a predicted vector to a projection of the next event's mean input embedding. In the [previous experiment](D:/Skynet-Training/serena-events-30m/results.md), a single constant vector scored better than the trained predictor in both domains. Averaging destroys order. Even a perfect optimizer cannot distinguish two different statements that have the same token counts through this target alone. The shared speech embedding and projection bias also reward predicting what every example has in common.

I checked the actual tokenizer and the original 48 held-out pairs, including location, recipient and latest-location questions. All 48 preserve token counts when the answer changes. Of those, 22 also preserve adjacent-pair counts, as do 1,790 of 3,600 training pairs. That matters because the memory address sums token and adjacent-pair features. The writer's value can still differ through its recurrent pathway. The whole model is not necessarily order-blind. The new target distinguishes 48/48 pairs at cosine distance above 0.00001 when each prompt is one event. This is a property of the representation before learning.

## From the literature to the experiments

| Research finding | Engineering decision and falsification test |
|---|---|
| [Contrastive predictive coding](https://arxiv.org/abs/1807.03748) learns from alternatives. [ConPono](https://aclanthology.org/2020.acl-main.439/) used nearby and unrelated negatives to teach discourse order. [MoCo](https://arxiv.org/abs/1911.05722) separated the number of comparisons from the size of a minibatch in vision. | A fixed training-only bank supplies hundreds of same-domain comparisons with a batch of two. The cheaper readout experiments additionally include a later passage from the same document. Test against repeating the prefix, token overlap and shuffled labels. A continuation can be plausible even if it is not the exact next passage. |
| [Whitening sentence embeddings](https://arxiv.org/abs/2103.15316) addresses shared directions. [data2vec](https://arxiv.org/abs/2202.03555) used contextual targets. Recent preprints on [linguistic ambiguity](https://arxiv.org/abs/2607.23531) and [JEPA evaluation](https://arxiv.org/abs/2605.15394) explain why latent prediction can fail to improve output. | Freeze the target table, omit the bias and speech offset, center on training rows only, and include directional products over distances 1 through 7. This is a cheap hand-designed baseline. It is neither full whitening nor a contextual teacher. Measure downstream next-token loss and generated answers. |
| [Counterfactual QA](https://aclanthology.org/2022.acl-long.117/) changes the context to change the answer. [Zoology](https://arxiv.org/abs/2312.04927) tests associative recall with multiple queries. [SQuAD 2.0](https://aclanthology.org/P18-2124/) includes plausible unanswered questions. | Keep every word fixed while swapping two roles. Ask both questions against both matrices. Require all four answers to be right. Then ask about an absent participant in the same passage. |
| [Fast-weight programmers](https://arxiv.org/abs/2102.11174) relate linear attention to writing associations. [Parallel DeltaNet](https://arxiv.org/abs/2406.06484) and [Gated DeltaNet](https://arxiv.org/abs/2412.06464) motivate targeted replacement. A [newer preprint](https://arxiv.org/abs/2605.22791) separates erase and write gates. | Compare additive writes with the delta rule under identical supervision. A batched triangular solve implements the serial corrections on short events. Unit tests check values and gradients against a literal loop. Separate erase and write gates remain untested here. |
| [End-to-end test-time training](https://arxiv.org/abs/2512.23675) learns an adaptation mechanism for long contexts. [Synthetic transfer studies](https://arxiv.org/abs/2410.22316) caution against relying on one retrieval task. | Keep changes to fast state separate from changes to the core. A process restart with an explicitly restored matrix can establish durable storage. Showing a better learning algorithm requires improvement on new tasks with the same budget after resetting episodic state. |

### What human studies suggest

* [Frankland and Greene](https://pubmed.ncbi.nlm.nih.gov/26305927/) decoded agent and patient roles from different temporal cortex patterns across verbs. This motivates testing whether the answer tracks a binding when the same two people swap positions.
* [Berron and colleagues](https://pubmed.ncbi.nlm.nih.gov/27445136/) found differentiated representations of similar scenes in the human dentate gyrus. [Chen and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC4725111/) measured stronger CA1 mismatch responses when a stronger sequence prediction was violated. Similar distractors and within-document ordering tests give these ideas measurable counterparts here. A model that only identifies the subject matter should struggle with order.
* [Schapiro and colleagues](https://www.nature.com/articles/s41467-018-06213-1) linked rest replay to weaker memories and later performance. The next replay experiment should compare equal amounts of uniform and weak-item replay while scoring unrelated memories for regressions. These runs interleave old and new examples. They do not test sleep or prioritized replay.

These are analogies for designing interventions. The human studies establish neither the appropriate token distances nor a biological identity for a Serena region.

## Controls and interpretation

All runs used the local GPU and the 3,200-update regional overlay as the source. The trials use seeds 7, 19 and 41 on the same evaluation material. This checks training stability, not replication on three independent test sets. No trial writes back to the base model. These repeated diagnostics should be treated as development data.

The split audit caught two dialogue prefixes shared with the full training corpus in a first pass. I replaced them, kept the 1,536 training rows byte-identical and recomputed validation states. The numbers below use the cleaned split. Each of the 128 evaluation documents contributes one prefix of 63 content tokens plus BOS and two 64-token continuations. None of those three exact spans occurs anywhere in either input training file. This does not exclude semantic paraphrases, data encountered in earlier unrelated pretraining, or shorter repeated phrases.

### A. How much is readable from a frozen prefix?

One small neural readout per row configuration, trained for 96 updates of 32 examples. Each minibatch stays in one domain. The target and scaling statistics use only training data. The network sees only the first 64 positions. The evaluator compares its prediction to eight continuations in the same domain, and separately asks if it prefers the immediate continuation over the following segment of the same document. Values are percentages, averaged over three seeds for trained rows. Chance is 12.5% and 50% respectively.

| Input and training | Dialogue, 1 of 8 | Stories, 1 of 8 | Dialogue, immediate vs later | Stories, immediate vs later |
|---|---:|---:|---:|---:|
| Fixed direction | 12.50 | 12.50 | 45.31 | 43.75 |
| Reuse current event representation | 28.12 | 59.38 | 37.50 | 50.00 |
| Token overlap weighted by training document frequency | **68.75** | **84.38** | 59.38 | 59.38 |
| Last hidden state, contrastive | 48.96 | 32.81 | 84.38 | 53.65 |
| Subconscious state alone, contrastive | 51.04 | 43.75 | 82.29 | 49.48 |
| Mean hidden state alone, contrastive | 68.23 | 44.27 | 85.42 | 54.17 |
| Mean hidden + subconscious, cosine | 36.46 | 28.65 | 65.62 | 52.08 |
| Mean hidden + subconscious, contrastive | 66.15 | 45.83 | **85.42** | 54.69 |
| Same network, shifted training labels | 10.94 | 11.46 | 50.00 | 51.56 |

The dialogue ordering score is interesting. It could reflect turn structure, repeated formatting or speaker cadence. The mean hidden state alone ties the combined model. Token overlap wins both eight-way comparisons. The experiment gives no clear evidence of a unique subconscious contribution. The fixed grouping of the eight choices is another source of uncertainty.

### B. Can the real network use correct feedback?

Six matched runs each trained 10,365,696 parameters in Serena's actual prediction, subconscious update and feedback pathways. Everything else stayed frozen. Each arm starts from identical weights with a fresh optimizer, 32 updates, batch 2, length 128, two successive 64-token chunks, AdamW at 0.0003, LM and reasoning losses plus a 0.05 prediction coefficient. The baseline uses the original cosine loss. The experimental arm uses the ordered, centered representation against up to 768 same-domain training negatives, masking near duplicates. The full-model experiment changes both target and loss. Its loss scale differs and it does not isolate either effect. The predictor still feeds an older downstream error representation. Matching the two spaces is an open problem.

Each validation pass scores the next 64 tokens per document. The intervention changes only feedback across eight documents in one domain. Recurrence, fast weights and the input remain correct. Lower next-token negative log likelihood (NLL) is better. A positive change after shuffling or zeroing means the true feedback helped. Changes are in nats per token.

| Domain and method | NLL | Correct next token | Shuffle prediction | Shuffle subconscious | Shuffle both | Zero both |
|---|---:|---:|---:|---:|---:|---:|
| Dialogue, initial | 1.777500 | 59.16% | +0.000264 | +0.000798 | +0.001120 | +0.000235 |
| Dialogue, cosine | 1.785142 | 59.48% | -0.000101 | +0.001268 | +0.001662 | -0.005479 |
| Dialogue, bank | 1.785370 | 59.48% | -0.000066 | +0.001680 | +0.001604 | -0.005003 |
| Stories, initial | 2.748135 | 38.50% | +0.000111 | +0.002155 | +0.002204 | +0.003193 |
| Stories, cosine | 2.744545 | 38.74% | -0.000148 | +0.000685 | +0.000814 | +0.001209 |
| Stories, bank | 2.744006 | 38.81% | +0.000071 | +0.001244 | +0.001214 | +0.001796 |

On stories the bank beat cosine in each seed, by just 0.000539 nats on average. On dialogue it lost by 0.000228. Both methods worsened dialogue NLL from the starting checkpoint. Zeroing feedback improved dialogue NLL after both methods. A useful safeguard for future work is to learn when to suppress feedback and compare with a permanently muted pathway.

For the bank, paired 95% descriptive bootstrap ranges for the cost of shuffling both signals were [-0.000995, 0.004028] on dialogue and [-0.001695, 0.004561] on stories. Both include zero. I first averaged per-document differences across seeds, then resampled the eight groups of eight documents 5,000 times with random seed 439. There are only eight groups per domain. Results are exploratory and were inspected during development.

### C. Can a learned weight matrix answer a question after a restart?

This experiment uses **a separate 612,994-parameter module**. It shares Serena's frozen token embeddings, part of its input projection, and the tied 1,024-token output vocabulary. The encoder, gates, keys, values and generator were newly trained. The encoder processes a completed passage, then writes a single 128 by 128 float32 matrix (64 KiB). It has no question during the write. A second process reloads the learned module and the matrix. Its neural inputs are the matrix and a question. It decodes from BOS without a list of destinations or a gold prefix. The scorer compares normalized generated text to the answer. Teacher forcing is used only during training.

The supervised curriculum contains 4,800 location questions, arranged in blocks of four. The model sees both questions about both versions of the passage. At evaluation, the 96 fresh blocks hold out full pairs of people combined with pairs of places. Individual names and places can be familiar. The order-insensitive control cannot solve a whole block by construction. It got 137, 132 and 126 of 384 questions right. Ordinary ordered training solved every block. Adding a contrastive margin to the answer loss did not improve that result.

| Ordered reader after restart | Seed 7 | Seed 19 | Seed 41 |
|---|---:|---:|---:|
| Fresh bindings | 384 | 384 | 384 |
| Follows the replacement facts when matrix is swapped | 384 | 384 | 384 |
| Empty matrix, correct by chance or bias | 46 | 28 | 28 |
| New verbs and question phrasing | 384 | 378 | 381 |
| Unfamiliar names | 285 | 267 | 260 |
| Four people | 384 | 384 | 384 |
| Place appears before person | 26 | 18 | 17 |
| Long gap between person and place | 72 | 104 | 84 |
| Unfamiliar destinations | 0 | 0 | 0 |
| Person later moved | 4 | 1 | 1 |
| Person missing, expected unknown | 0 | 0 | 0 |

Every row has 384 questions per seed. Several conditions reuse facts and templates. Swapping matrices yielded zero answers correct against the original facts. All 384 absent questions in every seed elicited a familiar destination. The question encoder pools tokens without preserving question order and the passage convolution reaches only 15 tokens each way. These results are consistent with local name matching and a learned set of ten destinations.

### D. Test the shortcut by correcting an existing memory

Each initial ordered model continued for 320 small updates, with 64 questions per batch and AdamW at 0.001. I mixed 1,600 correction events with the original 1,200 groups. Each correction event describes three people. One moves again. The update sentence comes after that person's first fact, and can come before unrelated facts. The questions cover the person who moved, two unchanged people, and an absent person. "Unknown" is a supervised answer, generated in the same vocabulary as every other response.

I compared additive writing and a delta rule. The latter computes a residual against the value already stored under each key before writing. Both models use exactly the same trainable parameter shapes. I then varied names consistently within about half the training groups using artificial names. Neither list of held-out names occurs in this supervised augmentation. The budget matches by examples and optimizer steps. Token counts vary slightly because the names tokenize differently.

Scores are **complete events out of 192**. One mistake on any of the four questions loses the event. Each cell shows seeds 7, 19 and 41 in order. The unseen-name events use a second set of 20 names, familiar wording and previously unused combinations. The rephrasing test changes wording with familiar names. The supervised task remains restricted to ten destinations.

| Method | Familiar wording, fresh facts | Rephrased | New people and corrections |
|---|---|---|---|
| Before correction training | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Additive, familiar names | 178 / 179 / 174 | 52 / 130 / 109 | 8 / 5 / 6 |
| Delta, familiar names | 192 / 192 / 192 | 136 / 173 / 147 | 10 / 22 / 21 |
| Additive, varied names | 180 / 180 / 179 | 92 / 36 / 70 | 128 / 98 / 94 |
| Delta, varied names | **192 / 192 / 192** | 160 / 167 / 105 | **152 / 125 / 126** |

The largest change on unseen people came from varying names during training. With the same varied curriculum, residual writes beat additive writes on complete unseen-name events in all three runs. The variation did not consistently improve rephrasing. All four trained configurations retained all 96 original fresh blocks. This only measures retained performance on the simple location task.

I wrote the varied-name delta matrices to disk and tested in another Python process. On the earlier stress tests the three readers now answered 376 / 361 / 348 of 384 moves and 384 / 374 / 384 absent-person questions correctly. The move stress case alone can be solved by choosing the last place. The four-query events above control for that shortcut. Fresh and swapped-target scores stayed at 384/384 per seed. Empty matrices gave zero correct answers on the answerable fresh set.

There are hard failures. Across seeds the updated reader got only 6 to 12 of 384 place-before-person questions, 60 to 105 long-gap questions and **zero unfamiliar destinations**. It can bind and correct familiar values under a constrained grammar. The best interpretation is supervised acquisition of a limited procedure. These results do not demonstrate core-weight learning from reading, self-directed learning, or recursive improvement.

## What would justify scaling?

1. Test the same facts written in both directions with intervening text, novel destinations and unrelated questions. Reserve new examples before selecting a model. Compare a trainable copy mechanism, motivated by [pointer-generator networks](https://aclanthology.org/P17-1099/), with ordinary decoding. A weight-only version would have to reconstruct unfamiliar token sequences from the stored state without the original text.
2. Train a bounded connection into Serena's **own** language head. Compare identical inputs with correct, zero, shuffled and stale writes while scoring complete generated answers. Include a muted feedback baseline and a matched network trained without the new memory. Require benefits on different document samples and seeds with no meaningful regressions in ordinary language.
3. Separate persistent episodic storage from durable changes to the learner. Compare a cold restart with and without the stored matrix and a frozen versus trained writer, then measure how many examples it takes to learn a different task. Only consider a longer run once the extra pathway consistently beats simple baselines.

## Reproduce short runs

Run from the repository in the existing WSL GPU environment. The output directory must be fresh. The first command that builds the cache loads the full model. Subsequent readout and memory trials reuse its frozen features. The optional regional comparison loads the full model once more but saves only metrics. The old split was replaced before the reported comparisons. A new cache already applies the complete filter.

```bash
set -eu
source .venv-gpu/bin/activate
D=/mnt/d/Skynet-Training
OUT=$(mktemp -d "$D/short-repeat-XXXXXX")
C="$OUT/clean.safetensors"
python -m serna.event_cache --data "$D/serena-overnight/data" \
  --language "$D/serena-events-30m/trained" --output "$C"
python -m serna.contrastive --cache "$C" --output "$OUT/contrast-clean.json"
python -m serna.regional_trial --cache "$C" --output "$OUT/regional.json"
python -m serna.feedback_summary "$OUT/regional.json" > "$OUT/feedback-summary.json"
python -m serna.association_trial --cache "$C" --output "$OUT/binding-a"
python -m serna.revision_trial --cache "$C" --start "$OUT/binding-a" --output "$OUT/updates-a"
python -m serna.revision_trial --cache "$C" --start "$OUT/binding-a" --output "$OUT/updates-wide" --wide
for stage in write recall
do
  python -m serna.association_audit "$stage" --cache "$C" --models-dir "$OUT/binding-a" --output "$OUT/restart-a"
  python -m serna.association_audit "$stage" --cache "$C" --models-dir "$OUT/updates-wide" \
    --output "$OUT/restart-wide" --models delta-7 delta-19 delta-41
done
python -m unittest discover -s tests -q
```

The existing `custom train-language` entry point also accepts `--event-bank "$C"` with the corresponding `--continue-from`, `--event-length 64` and `--length 128`. Only fully valid later events from story or dialogue batches contribute to this optional loss. The older cosine objective remains the default for consecutive events. The bank is fixed to its source overlay, so rebuild it after changing the checkpoint.

Local artifacts are in `D:/Skynet-Training/serena-short-trials`. Use `contrast-clean.json` for section A, `regional.json` for B, `binding-a/report.json` and `restart-a/report.json` for C. Section D uses `updates-a-audit/report.json` (saved narrow models rescored on the new names), `updates-wide/report.json` and `restart-wide/report.json`. The earlier `contrast.json` predates split cleanup and is superseded.
