"""Delayed intervention tests and one sleep step on a private writer copy."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import torch
from torch.nn import functional as F

from .subconscious import Synapses
from .subconscious_regional import apply_rates
from .development import Evidence


@dataclass(frozen=True)
class Episode:
    ticket: int
    key: str
    confidence: float
    signal: float
    prior: Synapses
    trace: tuple
    rates: torch.Tensor
    used: bool


@dataclass(frozen=True)
class Probes:
    """Fresh practice probes. Only the evaluator and sleep loss see the targets."""
    keys: tuple[str, ...]
    retention: tuple[bool, ...]
    read: Callable[[Synapses], torch.Tensor]
    targets: torch.Tensor

    def __post_init__(self):
        n = len(self.keys)
        if (len(set(self.keys)) != n or not all(self.keys) or len(self.retention) != n
                or any(type(r) is not bool for r in self.retention)
                or not 0 < sum(self.retention) < n or self.targets.shape != (n,)
                or self.targets.dtype != torch.long):
            raise ValueError("Need distinct practice and retention probes with integer labels")

    def scores(self, memory):
        logits = self.read(memory).float()
        target = self.targets.to(logits.device)
        if (logits.ndim != 2 or len(logits) != len(self.keys) or logits.size(1) < 2
                or not logits.isfinite().all() or (target < 0).any()
                or (target >= logits.size(1)).any()):
            raise ValueError("Invalid probe logits or targets")
        return F.cross_entropy(logits, target, reduction="none"), logits.argmax(-1).eq(target)


def replay(writer, episodes, *, toggle=None):
    """Intervene on one transaction, holding later sensory codes and rates fixed.

    This isolates the write with a fixed feedback stream. It cannot estimate
    which different actions a fully interactive learner might have taken.
    """
    state = episodes[0].prior
    estimates = []
    for i, event in enumerate(episodes):
        candidate = state
        decisions = []
        for cue, outcome in event.trace:
            candidate, decision = writer(candidate, cue, outcome)
            decisions.append(decision.expected_gain)
        writable = event.rates.amax(-1).squeeze(1) > 0
        estimates.append(torch.stack(decisions)[:, writable].mean())
        if event.used != (i == toggle):
            candidate = writer.consolidate(candidate, decision)
            state = apply_rates(state, candidate, event.rates)
    return state, torch.stack(estimates)


def losses(probes, state):
    # Both branches start each prompt with clean recurrent state. The second
    # branch also discards fast weights, counters and all episode traces.
    fast, seen = probes.scores(state)
    slow, recalled = probes.scores(state.reset_to_slow())
    return .6 * fast + .4 * slow, seen, recalled


def cost(per_case, baseline, retention):
    # Penalize interference separately so a large practice set cannot drown
    # out a small number of previously learned skills.
    return (per_case[~retention].mean()
            + (per_case[retention] - baseline[retention]).relu().mean())


@torch.no_grad()
def evaluate_window(writer, episodes, active, probes, *, reference=None):
    reproduced, _ = replay(writer, episodes)
    if any(not torch.equal(x, y) for x, y in zip(reproduced.tensors(), active.tensors(), strict=True)):
        raise RuntimeError("Replay did not reproduce the observed learning trajectory")
    before, old_fast, old_slow = losses(probes, episodes[0].prior)
    after, new_fast, new_slow = losses(probes, active)
    keep = torch.tensor(probes.retention, device=after.device)
    control = cost(before, before, keep)
    actual = cost(after, before, keep)
    credits = []
    for i, event in enumerate(episodes):
        alternative, _ = replay(writer, episodes, toggle=i)
        other, _, _ = losses(probes, alternative)
        difference = cost(other, before, keep) - actual
        # For a rejected edit the counterfactual *includes* the proposal.
        credits.append(float(difference if event.used else -difference))
    lost = keep & old_fast & old_slow & ~new_fast & ~new_slow
    result = dict(tickets=[e.ticket for e in episodes], credits=credits,
                  gain=float(control-actual), practice_gain=float((before-after)[~keep].mean()),
                  established=int((keep & old_fast & old_slow).sum()),
                  lost_retention=[k for k, bad in zip(probes.keys, lost.tolist()) if bad])
    if reference is not None:
        # A persistent decline can look harmless against the previous window
        # once the old answer is already wrong. Always recheck the same
        # reference on THIS window's probes, even if its question mix changes.
        if reference is episodes[0].prior:
            base, fast, slow = before, old_fast, old_slow
        else:
            base, fast, slow = losses(probes, reference)
        established = keep & fast & slow
        def keys(mask):
            return [k for k, flag in zip(probes.keys, mask.tolist()) if flag]
        result["reference"] = dict(
            established=int(established.sum()),
            lost=keys(established & ~new_fast & ~new_slow),
            retained=keys(established & new_fast & new_slow),
            # Transfer probes are disjoint from the live questions. The
            # geometric mean of target probabilities also rewards a partial
            # improvement when the correct answer isn't yet top-ranked.
            transfer=float(((-after[~keep]).exp() - (-base[~keep]).exp()).mean()))
    return result


def window_evidence(reference, previously_lost):
    """Sleep has no matched resource measurement. Keep those terms neutral."""
    total = max(reference["established"], 1)
    repaired = previously_lost.intersection(reference["retained"])
    return Evidence(0., reference["transfer"], -len(reference["lost"])/total,
                    len(repaired)/total, 0.)


@torch.enable_grad()
def train_writer(source, episodes, probes, credits, lr):
    """Backpropagate through regional adapters and their writer, never the core."""
    if not 0 < lr <= .01:
        raise ValueError("Invalid sleep learning rate")
    writer = deepcopy(source).train().requires_grad_(True)
    with torch.no_grad():
        baseline, _, _ = losses(probes, episodes[0].prior)
    state, estimated = replay(writer, episodes)
    values, _, _ = losses(probes, state)
    if any(e.used for e in episodes) and not values.requires_grad:
        raise ValueError("Sleep requires a differentiable regional probe")
    keep = torch.tensor(probes.retention, device=values.device)
    # Critic targets are delayed marginal gains, never earlier answer correctness.
    # The remaining writer layers see the held-out practice loss through replay.
    targets = (estimated.new_tensor(credits) * 6).tanh()
    critic = F.mse_loss(estimated, targets)
    loss = cost(values, baseline, keep) + .1 * critic
    opt = torch.optim.Adam(writer.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(writer.parameters(), 2., error_if_nonfinite=True)
    opt.step()
    if not all(p.isfinite().all() for p in writer.parameters()):
        raise FloatingPointError("Invalid sleep update")
    opt.zero_grad(set_to_none=True)
    return writer.eval().requires_grad_(False), dict(
        loss=float(loss.detach()), critic_mse=float(critic.detach()), grad_norm=float(norm))
