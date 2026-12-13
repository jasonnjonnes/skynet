"""Choose which missing observation, if any, is worth seeking during recall."""
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .association_trial import delta_write
from .subconscious import features, forecast
from .world_value import prediction_features, objective


@dataclass(frozen=True)
class Search:
    cue: torch.Tensor
    actions: torch.Tensor
    values: torch.Tensor


def reinstate(state, cue):
    """Only perceived values can become the new active reminder."""
    working = state.working
    if working is None or working.associations is None or cue.ndim != 2:
        raise ValueError("Expected a single sensory cue per associative stream")
    hit = working.associations.evoke(cue[:, None], complete=True)
    return replace(state, working=replace(working, recalled=hit))


@torch.no_grad()
def alternatives(net, state, cue):
    """Predict the effects of either sign for each sensor, without consulting it.

    Missing features stay zero throughout. A table lookup would silently treat
    missing signs as negative, so these forecasts use the public feature basis.
    There is no task identifier, target, question, or raw experience lookup.
    """
    b, d = cue.shape
    variation = torch.eye(d, device=cue.device, dtype=cue.dtype)
    offsets = torch.stack((-variation, variation), 1)
    possible = cue[:, None, None] + offsets * (cue == 0)[:, None, None]
    possible = possible.flatten(1, 2)
    w, strength, evidence = state.working.associations.patterns(possible, complete=True)
    w = w.unflatten(-1, (d, -1))
    # The partially retrieved draft is the reference for internal alternatives.
    reference = net.matrix(state)
    cues = features(possible)
    predicted = (w * cues[:, :, None]).sum(-1)
    present = forecast(reference, cues)
    fast = torch.lerp(present, predicted, strength[..., None])
    slow = forecast(net.matrix(state, slow=True), cues)
    verifier = net._confidence(state, fast, slow)
    value = net.inquiry_value(prediction_features(state, cues, fast, slow))
    raw = torch.cat((torch.stack((
        evidence, strength, verifier.confidence.mean(-1), verifier.confidence.amin(-1),
        value, (fast - present).abs().mean(-1), (w - reference[:, None]).square().mean((-1,-2)).sqrt(),
    ), -1), verifier.prospects), -1)
    # Reversing the names of the two signs must not change the value of looking.
    left, right = raw.unflatten(1, (d, 2)).unbind(2)
    lo, hi = w.unflatten(1, (d, 2)).unbind(2)
    contrast = torch.stack((
        (hi - lo).square().mean((-1,-2)).sqrt(),
        F.cosine_similarity(hi.flatten(2), lo.flatten(2), dim=-1),
        state.working.recalled.strength.expand(b, d),
        (cue == 0).float().mean(1, keepdim=True).expand(b, d),
    ), -1)
    return torch.cat((torch.minimum(left,right),torch.maximum(left,right),contrast), -1)


@torch.no_grad()
def remember_detail(state, before, after):
    """Reinforce only the link between two actual perceptions.

    No imagined answer becomes a training target. The response-weight
    columns are untouched. A second internal hop can use the sensory echo.
    """
    if (before.shape != after.shape or before.ndim != 2
            or ((before != 0) & (before != after)).any()
            or not ((after == 0) | (after.abs() == 1)).all()):
        raise ValueError("Can only add observed sensory details")
    links = state.working.associations
    key = links.code(before[:, None])
    target = links.code(after[:, None])
    width = key.size(-1)
    change = (before != after).any(-1)[:, None, None]
    echo = links.links[..., :width]
    updated = links.links.clone()
    updated[..., :width] = echo + delta_write(key, target - key @ echo, .5 * change)
    return replace(state, working=replace(state.working, associations=replace(links, links=updated)))


class RecallPolicy(nn.Module):
    """Shared value of a sensory observation relative to leaving the cue alone."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(24))
        self.register_buffer("scale", torch.ones(24))
        self.register_buffer("visits", torch.zeros((), dtype=torch.long))
        self.head = nn.Sequential(nn.Linear(24,32), nn.SiLU(), nn.Linear(32,16),
                                  nn.SiLU(), nn.Linear(16,1))
        # An untrained policy defers. It cannot make a random positive bid.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, values):
        scaled = ((values - self.center) / self.scale).clamp(-6,6)
        return self.head(scaled).squeeze(-1) * .1

    @classmethod
    def load(cls, path, device):
        """Restore a practiced decision policy without its examples or optimizer."""
        policy = cls()
        policy.load_state_dict(load_file(path))
        if policy.visits.item() < 1 or not (policy.scale > 0).all() or any(
                not t.isfinite().all() for t in policy.state_dict().values()):
            raise ValueError("Invalid or unpracticed inquiry policy")
        return policy.to(device).eval().requires_grad_(False)

    def sleep(self, examples, gains, *, steps=120):
        """Fit delayed practice gains, with no gradient through experience."""
        if (examples.ndim != 3 or examples.size(1) < 2 or examples.size(-1) != 24
                or gains.shape != examples.shape[:2]
                or not len(gains) or steps < 1 or not examples.isfinite().all() or not gains.isfinite().all()):
            raise ValueError("Expected complete, finite practice decisions")
        x, y = examples.detach(), gains.detach()
        if not self.visits.item():
            self.center.copy_(x.mean((0,1)))
            self.scale.copy_(x.std((0,1), unbiased=False).clamp_min(1.e-5))
        self.requires_grad_(True)
        opt = torch.optim.AdamW(self.parameters(), lr=.003)
        with torch.enable_grad():
            for _ in range(steps):
                loss = objective(self(x), y, True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        opt.zero_grad(set_to_none=True)
        self.visits.add_(len(x))
        self.eval().requires_grad_(False)
        return float(loss.detach())


@torch.no_grad()
def explore(net, state, cue, table, inspect, policy, budget, cost):
    """Only the selected sensor is revealed. Stop is absorbing within a call."""
    if (type(budget) is not int or budget < 0 or not math.isfinite(cost) or cost < 0
            or cue.shape != (len(state.context), net.bits) or cue.device != table.device):
        raise ValueError("Invalid sensory inquiry")
    initial = cue
    cue = cue.clone().float()
    current = reinstate(state, cue)
    b, d = cue.shape
    actions = torch.full((b, budget), d, device=cue.device, dtype=torch.long)
    offers = cue.new_zeros(b, budget, d)
    ongoing = torch.ones(b, device=cue.device, dtype=torch.bool)
    for t in range(min(budget, d)):
        available = (cue == 0) & ongoing[:, None]
        if not available.any():
            break
        gain = policy(alternatives(net, current, cue)) - cost
        if not gain.isfinite().all():
            raise FloatingPointError("Invalid inquiry value")
        offers[:, t] = gain.masked_fill(~available, 0.)
        best, which = gain.masked_fill(~available, -torch.inf).max(1)
        ongoing = best > 0
        rows, = ongoing.nonzero(as_tuple=True)
        if not len(rows):
            break
        selected = which[rows]
        actual = inspect(rows.clone(), selected.clone())
        if (not isinstance(actual, torch.Tensor) or actual.shape != selected.shape
                or actual.device != cue.device or not (actual.abs() == 1).all()):
            raise ValueError("Reveal exactly one signed value for each requested row")
        cue[rows,selected] = actual.to(cue)
        actions[rows,t] = selected
        current = reinstate(state, cue)
    if (cue != initial).any():
        current = remember_detail(current, initial, cue)
    return current, Search(cue, actions, offers)
