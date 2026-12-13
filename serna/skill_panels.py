"""Procedural skill transfer worlds. Only observations enter a learner.

Each world has eight buttons in each family. Each button applies three
distinct conditional toggles simultaneously to the original input. Study,
promotion, support and exam inputs come from globally disjoint state pools.
Within a pool the eight buttons of a world/family use disjoint states. Other
worlds can reuse states in the same role. A complete button law repeats only
on the intentional repeat panel.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import random

import torch

from .circuit_baselines import fit, predict
from .circuit_exam import local_table
from .circuit_panels import unpack
from .circuit_world import BITS


FAMILIES = ("switch", "parity", "conjunction")
BUTTONS = 8
LENGTHS = dict(train=(32, 16), repeat=(16, 96), remix=(16, 96), novel=(16, 96))


@dataclass(frozen=True)
class Episode:
    x: torch.Tensor
    y: torch.Tensor
    q: torch.Tensor
    truth: torch.Tensor
    # Group indices below are for scoring only. Never pass these as inputs.
    world: torch.Tensor
    family: torch.Tensor
    button: torch.Tensor


def _partition(rng, family):
    """Reserve whole features, including every polarity, for exactly one role."""
    bits = [1 << i for i in range(BITS)]
    masks = bits if family == "switch" else [a | b for a,b in combinations(bits, 2)]
    rng.shuffle(masks)
    pools = {"train":[], "remix":[], "novel":[]}
    for i, mask in enumerate(masks):
        # Half for study, one sixth for the new ingredient in remix, and the
        # remaining third for novel. Even reversing an unseen sign is novel.
        role = "train" if i < len(masks)//2 else "remix" if i < 2*len(masks)//3 else "novel"
        low = mask & -mask
        if family == "parity":
            # Equal or opposite input signs respectively.
            pools[role].extend([(mask, 0, mask), (mask, low, mask ^ low)])
        else:
            patterns = (0, mask) if family == "switch" else (0, low, mask ^ low, mask)
            pools[role].extend((mask,p,p) for p in patterns)
    return pools


def _laws(seed, worlds):
    if type(worlds) is not int or worlds < 1 or type(seed) is not int:
        raise ValueError("Need an integer seed and positive world count")
    rng = random.Random(seed)
    pools = [_partition(rng, f) for f in FAMILIES]
    labels = {name:[] for name in LENGTHS}
    used = set()
    bits = [1 << i for i in range(BITS)]
    frequency = {role:Counter() for role in ("train", "novel", "remix")}
    for _ in range(worlds):
        for pool in pools:
            for role in ("train", "novel", "remix"):
                counts = frequency[role]
                for button in range(BUTTONS):
                    for _attempt in range(256):
                        predicates, forbidden = [], set()
                        if role == "remix":
                            # One old predicate from this button and another
                            # from a different button in the same study world.
                            source = labels["train"][-BUTTONS:]
                            donor = rng.choice([i for i in range(BUTTONS) if i != button])
                            for law in (source[button], source[donor]):
                                forbidden.update(rule[0] for rule in law)
                                choices = [r[1:] for r in law
                                           if r[1] not in {p[0] for p in predicates}]
                                predicates.append(rng.choice(choices))
                        while len(predicates) < 3:
                            assigned = {p[0] for p in predicates}
                            available = [p for p in pool[role] if p[0] not in assigned]
                            # Balance both signs of the available predicates.
                            minimum = min(counts[p] for p in available)
                            predicates.append(rng.choice([p for p in available if counts[p] == minimum]))
                        outputs = rng.sample([o for o in bits if o not in forbidden], 3)
                        if any(o & p[0] for o,p in zip(outputs, predicates)):
                            continue
                        law = tuple(sorted((o,*p) for o,p in zip(outputs, predicates)))
                        if law not in used:
                            used.add(law)
                            labels[role].append(law)
                            counts.update(predicates)
                            break
                    else:
                        raise RuntimeError("Unable to draw a distinct button law")
    labels["repeat"] = labels["train"]
    return labels


def stats(seed, worlds):
    """Counts are occurrences. A predicate ignores the destination bit."""
    laws = _laws(seed, worlds)
    seen = set(laws["train"])
    rules = {rule for law in seen for rule in law}
    predicates = {rule[1:] for rule in rules}
    report = {}
    for name, group in laws.items():
        rows = [r for law in group for r in law]
        report[name] = dict(buttons=len(group), distinct_laws=len(set(group)),
                            study_laws=sum(law in seen for law in group),
                            conditions=len(rows), distinct_conditions=len({r[1:] for r in rows}),
                            study_conditions=sum(r[1:] in predicates for r in rows),
                            study_condition_and_destination=sum(r in rules for r in rows))
    return report


def _apply(ids, laws):
    output, mask, first, second = laws.unbind(-1)
    value = ids[..., None] & mask[:, None]
    active = (value == first[:, None]) | (value == second[:, None])
    return unpack(ids ^ (active * output[:, None]).sum(-1))


def panels(seed, worlds, device):
    """Generate on CPU for identical panels when grading a GPU experiment."""
    laws = _laws(seed, worlds)
    g = torch.Generator().manual_seed(seed)
    groups = worlds * len(FAMILIES)
    count = groups * BUTTONS
    labels = torch.arange(count)
    states = torch.randperm(1 << BITS, generator=g)
    total = sum(a+b for a,b in LENGTHS.values())
    cursor = 0
    result = {}
    for name, lengths in LENGTHS.items():
        law = torch.tensor(laws[name], dtype=torch.long)
        data = []
        for length in lengths:
            width = len(states)*length//total
            pool = states[cursor:cursor+width]
            cursor += width
            order = torch.rand(groups, width, generator=g).argsort(1)[:, :BUTTONS*length]
            ids = pool[order].view(count, length)
            data.extend((unpack(ids), _apply(ids, law)))
        order = labels if name == "train" else torch.randperm(count, generator=g)
        data.extend((labels//(BUTTONS*len(FAMILIES)), labels//BUTTONS % len(FAMILIES), labels % BUTTONS))
        result[name] = Episode(*(t[order].to(device) for t in data))
    return result


@torch.no_grad()
def controls(ep, n=8):
    """Fit only the first n support transitions, without labels or exam answers."""
    if type(n) is not int or not 1 <= n <= ep.x.size(1):
        raise ValueError("Invalid support length")
    a,b = ep.x[:, :n], ep.y[:, :n]
    result = {m:fit(m, a, b)(ep.q) for m in ("lookup", "nearest")}
    result["local"] = predict(local_table(a, b), ep.q)
    return result


@torch.no_grad()
def score(ep, predictions, baseline="empty"):
    """Exact state accuracy and paired 95% intervals, resampling whole worlds.

    Each sampled world retains all its families and buttons. Inference is
    conditional on the same study library, feature partition and input pools.
    """
    if baseline not in predictions:
        raise ValueError("Missing comparison baseline")
    truth = ep.truth.cpu()
    key = ((ep.world.cpu()*len(FAMILIES) + ep.family.cpu())*BUTTONS + ep.button.cpu())
    order = key.argsort()
    if len(truth) % (BUTTONS*len(FAMILIES)) or not torch.equal(key[order], torch.arange(len(truth))):
        raise ValueError("Expected a balanced complete panel")
    rates = {}
    for name, predicted in predictions.items():
        if (predicted.shape != truth.shape or not predicted.is_floating_point()
                or not (predicted.abs() == 1).all()):
            raise ValueError("Predictions must be signed floating states matching exam shape")
        exact = (predicted.cpu() == truth).all(-1)[order]
        rates[name] = exact.view(-1, len(FAMILIES), BUTTONS, truth.size(1)).double().mean((2,3))
    worlds = len(rates[baseline])
    draws = torch.randint(worlds, (10000, worlds), generator=torch.Generator().manual_seed(54819))
    result = {}
    for name, grid in rates.items():
        per_world = grid.mean(1)
        delta = per_world - rates[baseline].mean(1)
        bounds = torch.quantile(delta[draws].mean(1), delta.new_tensor([.025, .975]))
        result[name] = dict(accuracy=float(per_world.mean()), delta=float(delta.mean()),
                            interval=bounds.tolist(), per_world=per_world.tolist(),
                            families=dict(zip(FAMILIES, grid.mean(0).tolist(), strict=True)))
    return result
