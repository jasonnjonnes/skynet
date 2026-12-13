"""Private simulator for shared reminders and independent, hidden rule changes."""
from dataclasses import dataclass

import torch

from .circuit_panels import unpack


@dataclass(frozen=True)
class Lesson:
    x: torch.Tensor
    y: torch.Tensor
    q: torch.Tensor
    truth: torch.Tensor
    active: torch.Tensor
    hidden: torch.Tensor
    diagnostic: torch.Tensor


def _anchors(visible, rng):
    """Reserve three public pairs differing on one of three masked features."""
    available = torch.zeros(4096, dtype=torch.bool)
    available[visible] = True
    anchors, masks, diagnostics = [], [], []
    for _ in range(3):
        missing = torch.randperm(12, generator=rng)[:3]
        diagnostic = missing[0]
        flip = 1 << int(diagnostic)
        starts = visible[available[visible] & available[visible ^ flip]]
        start = starts[torch.randint(len(starts), (), generator=rng)]
        pair = torch.stack((start, start ^ flip))
        available[pair] = False
        anchors.append(pair)
        masks.append(torch.zeros(12, dtype=torch.bool).scatter_(0, missing, True))
        diagnostics.append(diagnostic)
    return torch.stack(anchors).T.reshape(-1), torch.stack(masks), torch.stack(diagnostics)


def _draw(pool, free, inputs, repeats, rng, anchor=None):
    """Balance each shuffled block on three inputs without looking at outcomes."""
    code = ((pool[:, inputs] > 0).long() << torch.arange(3)).sum(1)
    ranks = torch.rand(len(pool), generator=rng)
    if anchor is not None:
        # This row was reserved before the first lesson was drawn.
        free[anchor] = True
        ranks[anchor] = 2.
    eligible = free[:, None] & (code[:, None] == torch.arange(8))
    if (eligible.sum(0) < repeats).any():
        raise ValueError("Insufficient unused configurations")
    rows = ranks[:, None].masked_fill(~eligible, -1.).topk(repeats, dim=0).indices
    free[rows] = False
    order = torch.rand(rows.shape, generator=rng)
    if anchor is not None:
        order[rows == anchor] = -1.
    return pool[rows.gather(1, order.argsort(1)).flatten()]


def _effects(states, kind, inputs, side, active, signs):
    a, b, c = (states[:, inputs] * signs[:3]).unbind(1)
    u, v, w = (states[:, side] * signs[3:]).unbind(1)
    focal = (a, a * b, (a + b + c).sign())[kind]
    effects = -torch.ones_like(states)
    effects[:, active] = torch.stack((focal, u, v * w), 1)
    return effects


def lessons(seed: int, lanes=6, *, unstructured=False):
    """Return A0, A1, A2, B0, B1, B2. Only x and y are study evidence.

    Masking the first reading of either member of a pair yields the same
    reminder. The mask and its differing coordinate are drawn independently
    of the wiring, rule families and signs. Never pass diagnostic or active
    to the learner. The public/private split matches continuous_worlds.
    With unstructured=True, the other 15 readings are a simple random
    sample without replacement. Probes, anchors and hidden rules stay fixed.
    """
    if type(seed) is not int or not 0 <= seed < 2**32 or type(lanes) is not int or lanes < 1:
        raise ValueError("Expected a 32-bit unsigned seed and positive lane count")
    layout, cues, study, exam = [torch.Generator().manual_seed(4 * seed + i) for i in range(4)]
    public, private = torch.randperm(4096, generator=torch.Generator().manual_seed(325979)).chunk(2)
    visible, probes = unpack(public), unpack(private)
    index = torch.full((4096,), -1, dtype=torch.long)
    index[public] = torch.arange(len(public))
    batches = [[] for _ in range(6)]
    for _ in range(lanes):
        anchors, masks, diagnostics = _anchors(public, cues)
        reserved = index[anchors]
        free = torch.ones_like(public, dtype=torch.bool)
        free[reserved] = False
        unseen = torch.ones_like(private, dtype=torch.bool)
        kinds = torch.randperm(3, generator=layout)
        shift = int(torch.randint(1, 3, (), generator=layout))
        for pair, kind in enumerate(kinds.tolist()):
            # Paired lessons address the same output with disjoint focal
            # inputs. Independent side channels avoid a common output code.
            wiring = torch.randperm(12, generator=layout)
            for member in range(2):
                j = pair + 3 * member
                inputs = wiring[3 * member:3 * member + 3]
                side = wiring[[7, 8, 11] if member else [9, 10, 11]]
                active = wiring[[6, 9, 10] if member else [6, 7, 8]]
                signs = 2 * torch.randint(2, (6,), generator=layout).float() - 1
                if unstructured:
                    pool, = free.nonzero(as_tuple=True)
                    chosen = pool[torch.randperm(len(pool), generator=study)[:15]]
                    free[chosen] = False
                    x = visible[torch.cat((reserved[j:j+1], chosen))]
                else:
                    x = _draw(visible, free, inputs, 2, study, reserved[j])
                q = _draw(probes, unseen, inputs, 4, exam)
                changes = _effects(torch.cat((x, q)), (kind + member * shift) % 3,
                                   inputs, side, active, signs)
                batches[j].append((x, -x * changes[:16], q, changes[16:], active,
                                   masks[pair], diagnostics[pair]))
    return [Lesson(*(torch.stack(field) for field in zip(*rows, strict=True))) for rows in batches]
