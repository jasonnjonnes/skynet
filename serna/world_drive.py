"""Learn whether the next observation will improve other predictions."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .subconscious import Synapses, forecast


DEFAULT_COST = .001
SCORE_SCALE = .05


@torch.no_grad()
def _features(mem: Synapses, options):
    """Summarize the current writer's beliefs before any outcome is revealed.

    Use the writer's recurrent state as the history. No hidden policy state
    survives a memory reset or moves between rows. The policy loss cannot
    reshape the writer to make future gains easier to predict.
    """
    if (mem.fast.ndim != 3 or options.ndim != 3 or not options.size(1)
            or len(options) != len(mem.fast) or options.size(-1) != mem.fast.size(-1)):
        raise ValueError("Expected [batch, choices, features] aligned with memory")
    fast = (forecast(mem.fast, options) * .5).tanh()
    slow = (forecast(mem.slow, options) * .5).tanh()
    unit = F.normalize(options, dim=-1, eps=1e-6)
    evidence = forecast(F.normalize(mem.evidence, dim=-1, eps=1e-6), unit)
    trace = forecast(F.normalize(mem.trace, dim=-1, eps=1e-6), unit)
    # Both high uncertainty and novelty can arise from pure noise. Neither
    # earns a reward. Similarity to past evidence helps distinguish repeats.
    fields = torch.stack((fast, slow, 1-fast.square(), 1-slow.square(),
                          (fast-slow).abs(), 1-evidence.abs(), 1-trace.abs(),
                          fast*evidence, fast*trace), -1)
    history = torch.stack(((1+mem.count[:, 0, 0]).rsqrt(),
                           mem.protection.mean((1, 2)),
                           mem.strategy.square().mean((1, 2))), -1)
    return torch.cat((fields.mean(2), fields.amax(2),
                      history[:, None].expand(-1, options.size(1), -1)), -1)


class WorldDrive(nn.Module):
    """Value of one more intervention relative to stopping at the current state.

    The same predictor scores every candidate. After choosing and observing
    one, call again with the updated writer state and remaining candidates.
    """
    def __init__(self, width=32):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(21, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, mem: Synapses, options, *, cost=DEFAULT_COST):
        """Return [B, K+1] decision logits and [B, K] predicted net gains.

        Index K stops and receives zero future progress and zero cost.
        Logits use a fixed temperature for sampling during practice.
        """
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Expected a finite nonnegative observation cost")
        gain = self.value(_features(mem, options)).squeeze(-1) * SCORE_SCALE - cost
        return F.pad(gain / .01, (0, 1)), gain

    @staticmethod
    def loss(gains, choice, before, after, *, cost=DEFAULT_COST):
        """Fit only the chosen action to improvement on independent practice probes.

        Higher probe scores are better. Use identical probes before and after
        the intervention. No next-state answers, unselected results or exam
        grades are needed here. Pass the same cost as in forward.
        """
        if (gains.ndim != 2 or choice.shape != gains.shape[:1] or choice.dtype != torch.long
                or before.shape != choice.shape or after.shape != choice.shape
                or not math.isfinite(cost) or cost < 0):
            raise ValueError("Expected one choice and two scores per row, and nonnegative cost")
        active = choice != gains.size(1)
        selected = F.pad(gains, (0, 1)).gather(1, choice[:, None]).squeeze(1)
        target = torch.where(active, after.detach() - before.detach() - cost, 0.)
        errors = (selected - target) / SCORE_SCALE
        return errors.square().sum() / active.sum().clamp_min(1)
