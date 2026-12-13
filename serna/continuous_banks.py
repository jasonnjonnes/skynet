"""Accumulate exact GLU chain-rule factors, without a second 5 GB set of banks."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .custom import REGIONS


def gradients(block, records):
    """Batched dW for both projections over every exchange and visible event.

    The GLU sees one copy of each region vector per active group. The
    upstream derivative is scaled by the same activity as the forward pass.
    The normal kernel already differentiated the inputs and firing strengths.
    """
    x, activity, grad = (torch.cat([v.flatten(0, 1) for v in vs], 0)
                         for vs in zip(*records, strict=True))
    up, down = block.bank_in, block.bank_out
    groups = activity.size(-1)
    weights = activity.flatten(1).T
    active = weights > 0
    length = max(1, int(active.sum(1).max()))
    rows = active.int().argsort(dim=1, descending=True, stable=True)[:, :length]
    region = torch.arange(len(up), device=x.device)[:, None] // groups
    inputs = x[rows, region].to(up.dtype)
    delta = (grad[rows, region].float() * weights.gather(1, rows)[..., None]).to(up.dtype)
    z = torch.bmm(inputs, up.mT)
    dz = torch.ops.aten.glu_backward(torch.bmm(delta, down), z, -1)
    return torch.bmm(dz.mT, inputs), torch.bmm(delta.mT, F.glu(z))


@contextmanager
def capture(core):
    records = [[] for _ in core.blocks]
    if any(not b.batched or hasattr(b, "collect_glu") for b in core.blocks):
        raise ValueError("Expected unclaimed packed regional banks")
    try:
        for block, rows in zip(core.blocks, records, strict=True):
            block.collect_glu = lambda x, a, g, rows=rows: rows.append((x, a, g))
        yield records
    finally:
        for block in core.blocks:
            del block.collect_glu


def _step(weights, gradient, moments, step, lr):
    """Factored second moment, unit RMS clipping and relative step per matrix.

    Keep moments in float32 even when the underlying GLUs are bfloat16.
    Do not introduce a decay or update an unobserved group.
    """
    g = gradient.float()
    row = g.square().mean(-1, keepdim=True)
    col = g.square().mean(-2, keepdim=True)
    if not moments:
        moments.extend([torch.zeros_like(row), torch.zeros_like(col)])
    r, c = moments
    r.lerp_(row, step ** -.8)
    c.lerp_(col, step ** -.8)
    g.mul_((r.mean(-2, keepdim=True) / r.clamp_min(1e-30)).sqrt_())
    g.mul_(c.clamp_min(1e-30).rsqrt_())
    def rms(a):
        return a.square().mean((-2, -1), keepdim=True).sqrt_()
    w = weights.float()
    scale = lr * rms(w).clamp_min(.001) / rms(g).clamp_min(1.)
    updated = (w - g * scale).to(weights.dtype)
    changed = (weights != updated).sum((-2, -1))
    valid = torch.isfinite(updated).all() & torch.isfinite(r).all() & torch.isfinite(c).all()
    weights.copy_(updated)
    return changed, valid


@torch.no_grad()
def update(core, records, moments, step, lr):
    """Apply a single delayed update, in place on the live packed views."""
    changes, valid = [], []
    for i, (block, rows) in enumerate(zip(core.blocks, records, strict=True)):
        if not rows:
            raise RuntimeError(f"No regional credit in block {i}")
        grads = gradients(block, rows)
        rows.clear()
        for key, grad in zip(("bank_in", "bank_out"), grads, strict=True):
            weights = getattr(block, key)
            counts = []
            for j, (w, g) in enumerate(zip(weights.split(12), grad.split(12), strict=True)):
                name = f"{i}.{key}.{j}"
                count, ok = _step(w, g, moments.setdefault(name, []), step, lr)
                counts.append(count)
                valid.append(ok)
            changes.append(torch.cat(counts))
        del grads, grad
    if not torch.stack(valid).all():
        raise FloatingPointError("Invalid regional weight update")
    counts = torch.stack(changes).view(len(core.blocks), 2, len(REGIONS), -1)
    return counts.sum(1)
