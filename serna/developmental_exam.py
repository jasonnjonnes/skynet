"""Fresh live sessions, matched single-prompt reading, and English retention."""

from collections import defaultdict
from statistics import fmean

import torch

from . import receptive_exam
from .language_school_exam import _score
from .studio_regional import RegionalChat


# Written for this exam. Neither these texts nor the conversations are lessons.
_ENGLISH = (
    "I put a postcard on the fridge so I would remember to call my aunt.",
    "A soft rattle woke us just before the first train crossed the valley.",
    "Could you save me a seat near the aisle if you get there first?",
    "We nearly missed the bus because neither of us had checked the time.",
    "The last two pears were still hard, so I left them on the windowsill.",
    "When the rain finally stopped, a crowd gathered around the little stage.",
    "A tiny crack in the pipe let water drip into the cupboard overnight.",
    "My brother always hums a different tune when he does the dishes.",
)

_DIALOGUES = (
    ("Hi Serena, how are you?", "I'm making soup for dinner. Any ideas?",
     "What did I say I was making?"),
)


def _summary(cases):
    rows = [row for case in cases for row in case["episodes"]]
    tokens = sum(row["answer_tokens"] for row in rows)
    return dict(pairs=len(cases), accuracy=fmean(r["correct"] for r in rows),
                ordering=fmean(c["ordered"] for c in cases),
                ties=sum(c["margin_shift"] == 0 for c in cases),
                margin_shift=fmean(c["margin_shift"] for c in cases),
                solved=fmean(c["solved"] for c in cases),
                loss=-sum(r["answer_score"]*r["answer_tokens"] for r in rows)/tokens)


def _reading(base, live):
    tokenizer = base.tokenizer
    bos = (tokenizer.token_to_id("<bos>"),)
    blocked = {tokenizer.token_to_id(t) for t in ("<bos>", "<eos>", "<unk>", "<pad>")}

    def encode(text):
        ids = tuple(tokenizer.encode(text, add_special_tokens=False).ids)
        if not ids or blocked.intersection(ids) or min(ids) < 0 or max(ids) >= base.system.vocabulary:
            raise ValueError("Text outside the active vocabulary")
        return ids

    # Reuse the exact episodes from the live path. Each target gets its own
    # causal prefix. The score helper uses fresh SPEECH states and batches
    # up to 512 padded input tokens with memory updates disabled.
    trials, rows = [], []
    for case in live["cases"]:
        for episode in case["episodes"]:
            prompt = " ".join((*episode["facts"], case["question"]))
            prefix = bos + encode(prompt)
            a, b = (encode(" " + episode[k]) for k in ("answer", "foil"))
            if a == b:
                raise ValueError("Indistinguishable alternatives")
            trials.append((prefix, sorted((a, b))))
            rows.append((episode, prompt, prefix, a, b))
    texts = [(text, encode(text)) for text in _ENGLISH]
    trials.extend((bos, [ids]) for _, ids in texts)
    scores = _score(base, trials)

    cases, topics = [], defaultdict(list)
    rows = iter(rows)
    for original in live["cases"]:
        episodes = []
        for _ in original["episodes"]:
            item, prompt, prefix, a, b = next(rows)
            gold, foil = -scores[prefix, a]/len(a), -scores[prefix, b]/len(b)
            episodes.append(dict(prompt=prompt, answer=item["answer"], foil=item["foil"],
                                 answer_tokens=len(a), foil_tokens=len(b), answer_score=gold,
                                 foil_score=foil, margin=gold-foil, correct=gold > foil))
        case = dict(topic=original["topic"], index=original["index"], **receptive_exam._paired(episodes))
        cases.append(case)
        topics[case["topic"]].append(case)
    reading = dict(summary=_summary(cases), cases=cases,
                   by_topic={k: _summary(v) for k, v in topics.items()})

    # Every sentence starts at BOS. Count each text token once, excluding EOS.
    tokens = sum(len(ids) for _, ids in texts)
    retention = dict(tokens=tokens, loss=sum(scores[bos, ids] for _, ids in texts)/tokens,
                     sentences=[dict(text=s, tokens=len(ids), loss=scores[bos, ids]/len(ids))
                                for s, ids in texts])
    return reading, retention


@torch.no_grad()
def evaluate(base, split, *, seed=13903, pairs=8):
    """Evaluate only the requested held-out split, without carrying its states forward.

    Ranking compares mean log probabilities of independent continuations.
    Only conversations contain spontaneous replies. Preserve silence verbatim.
    All losses are average negative natural log probabilities per token.
    """
    if split not in ("validation", "test"):
        raise ValueError("Choose a validation or test panel")
    if base.core.training:
        raise ValueError("Use the core in evaluation mode")
    chat = RegionalChat(base)
    live = receptive_exam.evaluate(chat, split, pairs, seed)
    reading, retention = _reading(base, live)
    conversations = []
    for dialogue in _DIALOGUES:
        state = None
        turns = []
        for message in dialogue:
            reply, state = chat.complete(message, state, max_tokens=12)
            turns.append(dict(message=message, reply=reply))
        conversations.append(dict(turns=turns))
    summary = dict(live=live["summary"], erased=live["erased"], one_prompt=reading["summary"],
                   retention_loss=retention["loss"], retention_tokens=retention["tokens"],
                   replies=sum(bool(t["reply"]) for c in conversations for t in c["turns"]))
    return dict(split=split, seed=seed, pairs=pairs, summary=summary, live=live,
                one_prompt=reading, retention=retention, conversations=conversations)
