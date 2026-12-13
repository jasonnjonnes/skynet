"""Read-only English exam on the regional core's native speech distribution."""

from collections import defaultdict
import math
from statistics import fmean

import torch
from torch.nn import functional as F

from .language import _logits, _precision


# Stay inside the packed regional inference kernel's padded token limit.
_BATCH_TOKENS = 512
_NEW_TOKENS = 12


def _batches(rows, reserve=0):
    batch = []
    for row in sorted(rows, key=len):
        if batch and (len(row) + reserve) * (len(batch) + 1) > _BATCH_TOKENS:
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def _forward(base, rows):
    tokenizer = base.tokenizer
    pad = tokenizer.token_to_id("<pad>")
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in rows], batch_first=True, padding_value=pad
    ).to(base.table.device)
    # _logits initializes an independent state for each row, uses direct
    # speech handoff, and disables all memory writes.
    with _precision(x.device):
        logits, _, _ = _logits(base.core, x, tokenizer.get_vocab_size(), valid=x.ne(pad))
    return logits


def _score(base, trials):
    """Sum causal next-token NLL over each entire continuation, excluding EOS."""
    # Many choices are single tokens. Reuse identical inputs, never concatenate
    # candidates or give a row any token beyond its own answer prefix.
    inputs = defaultdict(list)
    for prefix, answers in trials:
        for answer in answers:
            inputs[prefix + answer[:-1]].append((prefix, answer))
    scores = {}
    for batch in _batches(inputs):
        rows, positions, targets, keys = [], [], [], []
        for i, row in enumerate(batch):
            for prefix, answer in inputs[row]:
                rows.extend([i] * len(answer))
                positions.extend(range(len(prefix) - 1, len(row)))
                targets.extend(answer)
                keys.append((prefix, answer))
        logits = _forward(base, batch)
        losses = F.cross_entropy(logits[rows, positions], torch.tensor(targets, device=logits.device),
                                 reduction="none").tolist()
        if not all(map(math.isfinite, losses)):
            raise ValueError("Non-finite answer loss")
        start = 0
        for key in keys:
            end = start + len(key[1])
            scores[key] = sum(losses[start:end])
            start = end
    return scores


def _generate(base, prompts):
    """Decode from bare prompts with a common budget independent of references."""
    tokenizer = base.tokenizer
    blocked = [tokenizer.token_to_id(s) for s in ("<pad>", "<bos>", "<unk>")]
    eos = tokenizer.token_to_id("<eos>")
    responses = {}
    for batch in _batches(dict.fromkeys(prompts), reserve=_NEW_TOKENS):
        active = {prefix: [] for prefix in batch}
        for _ in range(_NEW_TOKENS):
            rows = [prefix + tuple(suffix) for prefix, suffix in active.items()]
            logits = _forward(base, rows)
            next_token = logits[range(len(rows)), [len(row) - 1 for row in rows]]
            next_token[:, blocked] = -torch.inf
            picks = next_token.argmax(-1).tolist()
            for prefix, token in zip(list(active), picks):
                if token != eos:
                    active[prefix].append(token)
                text = tokenizer.decode(active[prefix])
                responses[prefix] = text.partition("\n")[0].strip()
                if token == eos or "\n" in text:
                    del active[prefix]
            if not active:
                break
    return responses


def _summary(records):
    # Each record holds the gold answer first. A tie never gives credit to
    # the gold answer because of the order in which candidates were listed.
    tokens = sum(lengths[0] for lengths, _, _ in records)
    result = dict(questions=len(records), answer_tokens=tokens,
                  chance=fmean(1 / len(lengths) for lengths, _, _ in records))
    for name, index in (("", 1), ("without_passage_", 2)):
        losses = [r[index] for r in records]
        means = [[nll / n for nll, n in zip(row, r[0])] for row, r in zip(losses, records)]
        result[name + "loss"] = sum(row[0] for row in losses) / tokens
        result[name + "accuracy"] = fmean(row[0] < min(row[1:]) for row in means)
        result[name + "ties"] = sum(row[0] == min(row[1:]) for row in means)
        result[name + "total_logprob_accuracy"] = fmean(row[0] < min(row[1:]) for row in losses)
    result["passage_loss_gain"] = result["without_passage_loss"] - result["loss"]
    result["passage_accuracy_gain"] = result["accuracy"] - result["without_passage_accuracy"]
    return result


@torch.inference_mode()
def evaluate(base, lessons, *, max_generate=4):
    """Report gold nats/token, strict length-normalized ranks and greedy samples.

    Contrastive accuracy is separate from free response. The passage ablation
    removes only the passage, retaining the same question and answer suffix.
    Positive gains mean the passage helped. The exam never applies feedback.
    """
    lessons = list(lessons)
    if not lessons or type(max_generate) is not int or max_generate < 0:
        raise ValueError("Provide lessons and a nonnegative sample count")
    tokenizer = base.tokenizer
    bos = tokenizer.token_to_id("<bos>")
    special = {tokenizer.token_to_id(k) for k in ("<pad>", "<bos>", "<unk>", "<eos>")}

    def encode(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False).ids)

    trials, examples = [], []
    topics = set()
    for lesson in lessons:
        suffix = f"\nQuestion: {lesson.question}\nAnswer:"
        full = (bos,) + encode(lesson.passage + suffix)
        bare = (bos,) + encode(suffix)
        options = dict.fromkeys((lesson.answer, *lesson.choices))
        answers = [encode(" " + option) for option in options]
        if (len(set(answers)) != len(answers) or len(answers) < 2
                or any(not a or special.intersection(a) for a in answers)):
            raise ValueError("Expected distinct, fully encodable answers and distractors")
        trials.extend(((full, answers), (bare, answers)))
        # Cover distinct topics first, preserving input order within each pass.
        examples.append((lesson.topic in topics, full, lesson))
        topics.add(lesson.topic)

    chosen = sorted(examples, key=lambda row: row[0])[:max_generate]
    generated = _generate(base, [prefix for _, prefix, _ in chosen])
    scores = _score(base, trials)
    records, by_topic = [], defaultdict(list)
    for lesson, (full, answers), (bare, _) in zip(lessons, trials[::2], trials[1::2]):
        record = ([len(a) for a in answers], [scores[full, a] for a in answers],
                  [scores[bare, a] for a in answers])
        records.append(record)
        by_topic[lesson.topic].append(record)
    return dict(**_summary(records),
                by_topic={key: _summary(items) for key, items in by_topic.items()},
                generated=[dict(topic=q.topic, passage=q.passage, question=q.question,
                                generated=generated[p], reference=q.answer,
                                exact=generated[p] == q.answer) for _, p, q in chosen])
