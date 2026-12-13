"""Independent, non-generative verification of a proposed memory transaction."""
from dataclasses import dataclass

import torch
from torch import nn

from .subconscious import Synapses


@dataclass(frozen=True)
class Review:
    probabilities: torch.Tensor
    accept: torch.Tensor
    reject: torch.Tensor
    defer: torch.Tensor


@torch.no_grad()
def evidence(prior, candidate, old, new, old_slow, new_slow, *, variable=False):
    """Summarize observed log scores and matrix changes, without any probe keys.

    Regions for one stream are contiguous. Each observation gets equal weight.
    Neither the critic nor its self-reported confidence is used.
    """
    if (old.ndim != 2 or not len(old) or not old.shape[1] or (not variable and old.shape[1] != 4)
            or any(x.shape != old.shape for x in (new, old_slow, new_slow))
            or prior.fast.shape != candidate.fast.shape or len(prior.fast) % len(old)):
        raise ValueError("Expected aligned observation windows and matching memory groups")
    b = len(old)

    def stats(t):
        z = t.float().reshape(b, -1)
        return torch.stack((z.mean(-1), z.std(-1, correction=0), z.amin(-1), z.amax(-1)), -1)

    behavior = (old, new, old_slow, new_slow, new-old, new_slow-old_slow,
                old-old_slow, new-new_slow)
    memory = (prior.fast.abs(), candidate.fast.abs(), (candidate.fast-prior.fast).abs(),
              prior.slow.abs(), candidate.slow.abs(), (candidate.slow-prior.slow).abs(),
              (candidate.fast-candidate.slow).abs(), candidate.protection)
    return torch.cat([stats(t) for t in (*behavior, *memory)], dim=-1)


class EditVerifier(nn.Module):
    """Four independent logits for gain, damage, transfer, and durable gain."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64),
                                 nn.SiLU(), nn.Linear(64, 4))
        self.register_buffer("center", torch.zeros(64))
        self.register_buffer("scale", torch.ones(64))
        # Untrained checkers must never authorize a write.
        self.register_buffer("ready", torch.tensor(False))
        self.register_buffer("threshold", torch.tensor(.5))

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.size(-1) != 64:
            raise ValueError("Expected [batch,64] independent evidence")
        norm = (inputs.detach().float() - self.center) / self.scale
        return self.net(norm.clamp(-8., 8.))

    @staticmethod
    def utility(p):
        gain, harm, transfer, durable = p.unbind(-1)
        return (gain + transfer + durable + 1 - harm) * .25

    @torch.no_grad()
    def review(self, inputs):
        logits = self(inputs)
        valid = (inputs.isfinite().all(-1) & logits.isfinite().all(-1) & self.ready
                 & self.threshold.isfinite())
        p = torch.where(valid[:, None], logits.sigmoid(), .5)
        score = self.utility(p)
        accept = valid & (score >= self.threshold)
        reject = valid & ~accept & (score < self.threshold - .10)
        return Review(p, accept, reject, ~(accept | reject))


@torch.no_grad()
def select_memory(prior, candidate, accept):
    """Commit or restore an entire transaction, including traces and counters."""
    if (accept.ndim != 1 or not len(accept) or accept.dtype != torch.bool
            or len(prior.fast) % len(accept)):
        raise ValueError("One boolean decision per stream")
    choose = accept.repeat_interleave(len(prior.fast) // len(accept))
    pairs = list(zip(prior.tensors(), candidate.tensors(), strict=True))
    for old, new in pairs:
        if old.shape != new.shape or len(old) != len(choose):
            raise ValueError("Incompatible proposals")
        choose = choose & new.flatten(1).isfinite().all(-1)
    # A broken region invalidates every region of this proposal.
    groups = len(choose) // len(accept)
    choose = choose.view(-1, groups).all(1).repeat_interleave(groups)
    return Synapses(*(torch.where(choose.view(-1, *([1] * (new.ndim-1))), new, old)
                      for old, new in pairs))
