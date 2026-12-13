"""Bounded writer rehearsal using previous practice transitions only."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .subconscious import Synapses, forecast


@dataclass(frozen=True)
class ReplayBatch:
    """One writer decision per row. No exam or promotion probes."""
    before: Synapses
    cue: torch.Tensor
    observed: torch.Tensor
    probes: torch.Tensor
    targets: torch.Tensor
    priority: torch.Tensor

    @classmethod
    @torch.no_grad()
    def capture(cls, record, probes, targets, predicted, actual, loss, *,
                confidence, correct, gained, disagreement, novelty, grouped):
        # Practice feedback only. Keep both newly lost answers and successful
        # combinations eligible. Novelty alone has a small, bounded influence.
        surprise = (predicted - (6*actual).tanh()).abs()
        mistaken = (confidence.square()*(1.-correct)).mean((1,2))
        priority = (surprise + loss + mistaken + .5*gained + .25*disagreement
                    + .1*novelty + .5*grouped)
        if priority.shape != (len(probes),):
            raise ValueError("Expected one replay priority per experience")
        return cls(*record, probes.detach(), targets.detach(), priority)

    @classmethod
    def join(cls, records):
        def join(values):
            return torch.cat(tuple(values))
        memory = Synapses(*(join(column) for column in zip(
            *(row.before.tensors() for row in records), strict=True)))
        return cls(memory, *(join(getattr(row, field) for row in records)
                             for field in ("cue","observed","probes","targets","priority")))

    def select(self, size, key, mode):
        if size < 1 or mode not in ("uniform","selective"):
            raise ValueError("Expected a positive replay budget and known mode")
        size = min(size,len(self.priority))
        rng = torch.Generator(device=self.cue.device).manual_seed(key)
        order = torch.randperm(len(self.priority),device=self.cue.device,generator=rng)
        if mode=="selective":
            # Equal compute and examples. Include a random half to avoid
            # training only on failures and starving previously useful cases.
            high = order[self.priority[order].argsort(descending=True, stable=True)[:(size+1)//2]]
            available = torch.ones_like(self.priority,dtype=torch.bool)
            available[high] = False
            order = torch.cat([high,order[available[order]]])
        keep = order[:size]
        memory = Synapses(*(v[keep] for v in self.before.tensors()))
        return ReplayBatch(memory,self.cue[keep],self.observed[keep],self.probes[keep],
                           self.targets[keep],self.priority[keep])

    def loss(self, writer):
        # Replay the actual private local update without rerunning the core or
        # reinstating an old episode's context in the active learner.
        candidate, decision = writer(self.before,self.cue,self.observed)
        candidate = writer.consolidate(candidate,decision)
        def score(w):
            return F.logsigmoid(forecast(w,self.probes)*self.targets).mean(1)
        fast = score(candidate.fast)
        slow = score(candidate.slow)
        credit = (6*(fast.detach()-score(self.before.fast))).tanh()
        return -fast.mean()-.35*slow.mean()+.1*F.mse_loss(decision.expected_gain,credit)
