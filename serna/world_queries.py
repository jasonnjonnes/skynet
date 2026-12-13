"""Exhaustive world probes and a transition-table baseline with partial knowledge."""

import torch

from .latent_world import ACTIONS, SIZE


def queries(hops, device):
    """Enumerate every start and action string in state-major lexicographic order."""
    if hops < 0:
        raise ValueError("hops must be nonnegative")
    count = ACTIONS ** hops
    rows = torch.arange(SIZE * count, device=device, dtype=torch.long)
    powers = ACTIONS ** torch.arange(hops - 1, -1, -1, device=device, dtype=torch.long)
    return rows // count, (rows[:, None] // powers) % ACTIONS


def truth(tables, seen, start, actions):
    """Evaluator-only rollout and whether every required edge was previously observed."""
    state = start.expand(len(tables), -1)
    covered = torch.ones_like(state, dtype=torch.bool)
    for action in actions.unbind(1):
        edge = state * ACTIONS + action
        covered &= seen.gather(1, edge)
        state = tables.gather(1, edge)
    return state, covered


def lookup(tables, seen, start, actions):
    """Propagate probability mass, distributing each unknown transition uniformly."""
    # Mask destinations before any query. The extra bin accumulates unknown mass.
    destinations = tables.masked_fill(~seen, SIZE)
    offsets = torch.arange(SIZE, device=start.device) * ACTIONS
    initial = torch.eye(SIZE, device=start.device, dtype=torch.float32)[start]
    probs = initial.expand(len(tables), -1, -1)
    for action in actions.unbind(1):
        edges = offsets + action[:, None]
        mass = probs.new_zeros((len(tables), len(start), SIZE + 1))
        mass.scatter_add_(2, destinations[:, edges], probs)
        probs = mass[..., :SIZE] + mass[..., SIZE:] / SIZE
    return probs
