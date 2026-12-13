"""Batched predictors fitted from one action's observed bipolar transitions."""
from dataclasses import dataclass

import torch

from .subconscious import effect, features, forecast


BITS = 12
RIDGE = .1


@torch.no_grad()
def predict(weights, q):
    """Apply signed change scores. Zero votes preserve the queried bit."""
    return torch.where(forecast(weights, features(q.to(weights))) > 0, -q, q)


@dataclass(frozen=True)
class _Linear:
    weights: torch.Tensor

    def __call__(self, q):
        return predict(self.weights, q)


def _ridge(x, target):
    # Solve the smaller of the dual and primal systems. Regularize the
    # constant feature too, using the same coefficient in either system.
    dual = x.size(1) < x.size(2)
    gram = x @ x.mT if dual else x.mT @ x
    gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
    solution = torch.linalg.solve(gram, target if dual else x.mT @ target)
    return (x.mT @ solution if dual else solution).mT.contiguous()


def _rules(x, target):
    # For bipolar data, maximizing agreement over either sign of one
    # feature is exactly maximizing absolute correlation with the effect.
    scores = target.mT @ x
    best = scores.abs().amax(-1, keepdim=True)
    # Sum tied signed votes without division to preserve exact prediction ties.
    # Both signs win for a zero correlation, so their contributions cancel.
    return scores.sign() * (scores.abs() == best)


def _indices(x):
    powers = 1 << torch.arange(BITS, device=x.device)
    return ((x > 0).long() * powers).sum(-1)


@torch.no_grad()
def fit(name, x, y):
    """Fit each batch row independently. Inputs are [world, observation, device].

    Ridge and rules expose .weights [world, device, 79] for repeated rollouts.
    The other arms store only sufficient statistics or observed examples.
    """
    if (x.ndim != 3 or x.size(-1) != BITS or x.size(1) < 1 or x.shape != y.shape
            or not x.is_floating_point() or not y.is_floating_point() or x.device != y.device):
        raise ValueError("Expected matching floating [batch, observations, 12] tensors")
    if name not in ("copy", "lookup", "majority", "nearest", "ridge", "rules"):
        raise ValueError(f"Unknown circuit baseline {name!r}")
    if name == "copy":
        return torch.clone

    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    observed = effect(x, y).to(dtype)
    if name in ("ridge", "rules"):
        basis = features(x.to(dtype))
        return _Linear((_ridge if name == "ridge" else _rules)(basis, observed))

    if name == "nearest":
        # Bipolar dot products are 12 - 2 * Hamming distance. Transfer
        # the closest observed edits and vote on ties, per output bit.
        keys = x.to(dtype).clone().mT

        @torch.no_grad()
        def nearest(q):
            similarity = torch.bmm(q.to(dtype), keys)
            ties = similarity == similarity.amax(-1, keepdim=True)
            votes = torch.bmm(ties.to(dtype), observed)
            return torch.where(votes > 0, -q, q)

        return nearest

    # A compact, world-local index into observations. Row zero means unseen.
    # With repeats, the last observation supersedes previous entries.
    batch, count, _ = x.shape
    index = torch.zeros(batch, 1 << BITS, dtype=torch.long, device=x.device)
    times = torch.arange(1, count + 1, device=x.device).expand(batch, -1)
    index.scatter_reduce_(1, _indices(x), times, reduce="amax")
    fallback = observed.sum(1, keepdim=True) > 0 if name == "majority" else None
    outcomes = y.clone()

    @torch.no_grad()
    def lookup(q):
        when = index.gather(1, _indices(q))
        row = (when - 1).clamp_min(0)
        known = outcomes.gather(1, row[..., None].expand(-1, -1, BITS))
        default = q if fallback is None else torch.where(fallback, -q, q)
        return torch.where(when[..., None] > 0, known.to(q), default)

    return lookup
