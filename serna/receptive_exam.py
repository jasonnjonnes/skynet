"""Read-only, paired comprehension checks on the live regional chat path.

Only observations enter the chat. Continuations are scored on disposable
branches, independently of the action Serena actually selected.
"""

from collections import Counter, defaultdict
from dataclasses import replace
import math
from statistics import fmean

import torch

from .custom import Action, Event
from .language import _precision
from .receptive_data import pair


@torch.no_grad()
def score(chat, step, state, question, answer, foil, *, use_recall=True) -> tuple[float, float]:
    """Mean natural log probability of each forced reply after the last MESSAGE.

    Include the leading space, exclude EOS. Reproduce complete()'s single-token
    speech events and blocked specials, without triggering an action or teaching.
    """
    def encode(text):
        return chat.tokenizer.encode(text, add_special_tokens=False).ids

    # Canonical ordering also keeps an identical option in the same GPU lane
    # across both sides of a pair, regardless of which answer is correct.
    options = sorted((answer, foil))
    ids = [encode(" " + text) for text in options]
    vocabulary = chat.system.vocabulary
    forbidden = {*chat.blocked, chat.eos}
    if (not answer.strip() or not foil.strip() or ids[0] == ids[1]
            or any(not row or forbidden.intersection(row) or min(row) < 0 or max(row) >= vocabulary
                   for row in ids)):
        raise ValueError("Expected two distinct, fully encodable replies")
    length = max(map(len, ids))
    tokens = torch.tensor([row + [chat.eos] * (length-len(row)) for row in ids], device=chat.device)
    if length > 1:
        # Both independent rows read exactly the same edits as the original
        # question. No candidate participates in skill retrieval or writing.
        row = torch.tensor([chat.bos, *encode(question)], device=chat.device)
        recalled, _ = chat.skills.recall(row)
        fast = (state.memory.fast + recalled.fast).repeat(2, 1, 1)
        edits = chat.system.edits(replace(state.memory, fast=fast))
        native = state.native.repeat_pairs()
        event = tokens.new_full((2,), Event.SPEECH)

    distribution = chat.readout(state) if use_recall and getattr(chat,"recall",None) is not None else None
    with _precision(chat.device):
        scores = []
        for i in range(length):
            if i:
                step = chat.model.observe(tokens[:, i-1:i], event, native, core_edits=edits,
                                          update_memory=False)
                native = step.state
            logits = chat.model.speech_logits(step.hidden[:, -1], vocabulary).float()
            logits[:, chat.blocked] = -torch.inf
            target = tokens[:, i:i+1]
            log_probs = logits.log_softmax(-1) if distribution is None else distribution.log_probs(logits)
            value = log_probs.expand(2, -1).gather(1, target)
            if distribution is not None:
                distribution.advance(target)
            scores.append(value.masked_fill(target == chat.eos, 0.))
        sums = torch.cat(scores, 1).sum(1).tolist()
    if not all(map(math.isfinite, sums)):
        raise FloatingPointError("Nonfinite reply score")
    a, b = (total / len(row) for total, row in zip(sums, ids))
    return (a, b) if answer == options[0] else (b, a)


def _read(chat, episode, *, erase=False):
    state = None
    observed = []
    if not erase:
        for message in episode.facts:
            step, state = chat.listen(message, state)
            observed.append(step.action)
    step, state = chat.listen(episode.question, state)
    a, b = score(chat, step, state, episode.question, episode.answer, episode.foil)
    actions = [Action(k).name for k in torch.cat([*observed, step.action]).tolist()]
    return dict(action=actions[-1], fact_actions=actions[:-1], answer_score=a,
                foil_score=b, margin=a-b, correct=a>b)


def _paired(rows):
    shift = sum(r["margin"] for r in rows)
    return dict(episodes=rows, margin_shift=shift, ordered=shift > 0,
                solved=all(r["correct"] for r in rows))


def _summary(cases):
    rows = [e for c in cases for e in c["episodes"]]
    shifts = [c["margin_shift"] for c in cases]
    return dict(pairs=len(cases), accuracy=fmean(e["correct"] for e in rows),
                ordering=fmean(s > 0 for s in shifts), ties=sum(s == 0 for s in shifts),
                margin_shift=fmean(shifts), solved=fmean(c["solved"] for c in cases),
                actions=dict(Counter(e["action"] for e in rows)),
                fact_actions=dict(Counter(a for e in rows for a in e["fact_actions"])))


@torch.no_grad()
def evaluate(chat, split, pairs, seed=7, *, erased=True):
    """Run two fresh histories per pair. Higher margins favor the correct reply.

    Margin shift is the change in preference for the same reply when the facts
    switch. Ordering counts strictly positive shifts. Solving a pair requires
    both replies to win independently. Erasing means starting at the question.
    """
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Expected a positive number of pairs")
    cases, controls, cache = [], [], {}
    topics = defaultdict(list)
    for index in range(pairs):
        left, right = pair(split, index, seed)
        if (left.question != right.question or left.topic != right.topic
                or left.answer != right.foil or right.answer != left.foil):
            raise ValueError("Expected the same question with reversed answers")
        rows = [dict(facts=list(e.facts), answer=e.answer, foil=e.foil, **_read(chat, e))
                for e in (left, right)]
        case = dict(index=index, topic=left.topic, question=left.question, **_paired(rows))
        if erased:
            # A fresh question has the same state for both alternatives. Keep
            # only scalar results, never a GPU state, across repeated controls.
            key = (left.question, left.answer, left.foil)
            if key not in cache:
                a = _read(chat, left, erase=True)
                b = dict(a, answer_score=a["foil_score"], foil_score=a["answer_score"],
                         margin=-a["margin"], correct=a["margin"] < 0)
                cache[key] = [a, b]
                cache[left.question, left.foil, left.answer] = [b, a]
            control = _paired(cache[key])
            controls.append(control)
            case["erased"] = control
        cases.append(case)
        topics[left.topic].append(case)
    return dict(split=split, seed=seed, pairs=pairs, summary=_summary(cases),
                by_topic={t: _summary(rows) for t, rows in topics.items()}, cases=cases,
                erased=_summary(controls) if erased else None)
