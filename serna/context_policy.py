"""Evidence selection from candidate differences, with delayed scalar feedback."""
from collections import Counter
from itertools import combinations

import torch
from torch.nn import functional as F

from .transfer_memory import words


def lexical(text, kind):
    clauses = [words(c) for c in text.split(".") if c.strip()]
    tokens = words(text)
    if kind == "pair":
        return Counter(tuple(sorted(p)) for clause in clauses for p in combinations(clause, 2))
    if kind == "literal":
        return Counter([tuple(tokens)])
    n = {"bag":1, "adjacent":2, "span":4}[kind]
    return Counter(tuple(c[i:i+n]) for c in clauses for i in range(len(c)-n+1))


def coordinates(text, kind, vocab):
    counts = lexical(text,kind)
    return torch.tensor([counts[key] for key in vocab],dtype=torch.float32)


def projection(cache):
    table = cache["embedding"].float()
    proj = F.linear(F.layer_norm(table, (table.size(1),)), cache["observe_projection.weight"].float())
    return F.layer_norm(proj, (proj.size(1),))


def interaction(text, tok, projected):
    # Generic within-clause co-occurrence. In the square of a sum,
    # each pair contributes an elementwise product to the address.
    clauses = [c.strip().lower() for c in text.split(".") if c.strip()]
    return torch.stack([projected[tok.encode(" "+c, add_special_tokens=False).ids].double().sum(0).square()
                        for c in clauses]).sum(0).float()


def text_features(pairs, kind, train_cues, tok, projected):
    unique = sorted({c for pair in pairs for c in pair})
    if kind in ("binding", "random"):
        vectors = {c:interaction(c,tok,projected) for c in unique}
    else:
        # Ignore unfamiliar lexical features. The vocabulary is determined
        # only by practice cues, with no task keys or reward information.
        vocab = sorted({term for c in train_cues for term in lexical(c,kind)})
        vectors = {c:coordinates(c,kind,vocab) for c in unique}
    return torch.stack([vectors[c] for pair in pairs for c in pair]).reshape(len(pairs),2,-1)


def contrast(pair):
    return F.normalize(pair[...,0,:]-pair[...,1,:],dim=-1)


def select(context, activity, *, mode="product", reward=None, weights=None):
    """One local outcome prediction per proposed write. No optimizer.

    This is an online critic over a context comparison. An action of 0
    selects the first candidate, an action of 1 selects the second.
    """
    if weights is not None and reward is not None:
        raise ValueError("Evaluation must be frozen")
    streams, length, width = context.shape
    if mode == "cue":
        activity = torch.ones_like(activity[..., :1])
    elif mode != "product":
        raise ValueError("Unknown controller")
    if weights is None:
        weights = context.new_zeros(streams, activity.size(-1), width)
    actions = []
    for i in range(length):
        cue, act = context[:,i], activity[:,i]
        # A simple additive activity term would cancel in a comparison
        # because both candidates come from the same activity.
        expected = ((weights @ cue.unsqueeze(-1)).squeeze(-1) * act).sum(1)
        choice = (expected < 0).long()
        actions.append(choice)
        if reward is not None:
            received = reward(i,choice)
            if received.shape != choice.shape or not torch.all((0 <= received) & (received <= 1)):
                raise ValueError("Expected one scalar reward per stream")
            direction = 1-2*choice
            error = (2*received-1) - direction*expected
            change = (error*direction)[:,None,None] * act[:,:,None] * cue[:,None,:]
            weights.mul_(.95).add_(change,alpha=.65)
    return torch.stack(actions,1), weights
