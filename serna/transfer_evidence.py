"""Optional non-gradient memory of how often a relation preserves an attribute."""
import random

import torch
from torch.nn import functional as F

from .transfer_memory import HALF, Lexicon


def demonstrations(seed=791231, *, reverse=False):
    """Synthetic game observations. Only raw shuffled statements enter the writer."""
    rng = random.Random(seed)
    pool = set()
    def noun():
        while True:
            token = "".join(rng.choices("bdfgklmnprstvwz", k=5))
            if token not in pool:
                pool.add(token)
                return token

    examples = []
    for phrase, shared in (("is made of", True), ("is independent of", False),
                           ("is next to", False), ("is composed of", True),
                           ("is tavled by", True), ("is wexled by", False)):
        for verb in ("gathers", "orders", "paints", "collects"):
            items, parents, labels = [[noun() for _ in range(3)] for _ in range(3)]
            # A cycle gives mismatching outcomes without changing vocabulary.
            for i, (child, parent) in enumerate(zip(items, parents)):
                target = i if shared != reverse else (i+1) % 3
                examples.extend([f"A {child} {phrase} {parent}.",
                                 f"{parent.capitalize()} {verb} {labels[i]}.",
                                 f"A {child} {verb} {labels[target]}."])
    rng.shuffle(examples)
    return examples


def relation_address(net, lex, ids):
    # Attend to the interval between the model's soft source and destination.
    w, _ = net.roles(lex, ids)
    left = w[:, 0].cumsum(1) - w[:, 0]
    right = w[:, 2].flip(1).cumsum(1).flip(1) - w[:, 2]
    return F.normalize(((left * right)[:, None] @ lex.entity[ids]).squeeze(1), dim=-1)


@torch.inference_mode()
def learn(net, tok, observations):
    lex = Lexicon(tok, net.codes, observations)
    ids = lex.encode(observations)
    weights = net.write(lex, ids[None])[0]
    source, pred, value = [F.normalize(x, dim=-1) for x in weights[:, :3*HALF].chunk(3, dim=-1)]
    # A candidate A -> B is supported when A and B are both observed
    # doing the same thing. Their observed outcomes may agree or conflict.
    same_source = (source @ source.T > .9).float().fill_diagonal_(0)
    next_source = (value @ source.T > .9).float().fill_diagonal_(0)
    shared_pred = (pred @ pred.T > .9).float().fill_diagonal_(0)
    agreement = (value @ value.T).clamp(0, 1)

    def pool(v):
        return ((same_source @ (shared_pred*v)) * next_source).sum(1)

    support = pool(1.)
    seen = support > 0
    if not seen.any():
        raise ValueError("No comparable outcomes found")
    rate = pool(agreement)[seen] / support[seen]
    return torch.cat((relation_address(net, lex, ids)[seen], rate[:, None]), dim=-1)


def apply(net, lex, ids, memory, evidence):
    """Only affect the transfer coefficient. No token payload enters this memory."""
    n, m = memory.shape[:2]
    keys = relation_address(net, lex, ids.flatten(0, 1))
    scores = keys @ evidence[:, :-1].T
    match = (scores > .95).float()
    count = match.sum(1)
    estimate = ((match @ evidence[:, -1]) / count.clamp_min(1)).view(n, m)
    result = memory.clone()
    column = 3 * HALF
    result[..., column] = torch.where(count.view(n, m) > 0, estimate, memory[..., column])
    return result
