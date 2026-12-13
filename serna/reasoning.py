"""Bounded, causal latent revision for the regional model."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class ReasoningTrace:
    # Training retains counterfactual continuations even when a position stopped.
    drafts: tuple[Tensor, ...]
    continue_logits: tuple[Tensor, ...]
    depth: Tensor


def apply_reasoning_hook(name, callback, value, *args):
    """Keep external changes differentiable and compatible with native tensors."""
    if not callable(callback):
        raise ValueError(f"{name} must be callable")
    expected_spec = (value.shape, value.device, value.dtype)
    result = callback(value, *args)
    if not isinstance(result, Tensor) or (result.shape, result.device, result.dtype) != expected_spec:
        raise ValueError(f"{name} must preserve tensor shape, device and dtype")
    return result


class ReasoningLoop(nn.Module):
    """Re-read the causal evidence using the current draft, then decide whether to revise."""

    limit = 3

    def __init__(self, width, regions):
        super().__init__()
        self.regions = regions
        d = width // len(regions)
        self.evidence = nn.Linear(width, 2 * d, bias=False)
        self.query = nn.Linear(2 * d, d, bias=False)
        self.predict = nn.Linear(d, d, bias=False)
        self.review = nn.Linear(4 * d, 2 * d)
        self.continue_head = nn.Linear(d, 1)
        self.revise = nn.Linear(d, width, bias=False)
        nn.init.constant_(self.continue_head.bias, 0.25)

    def forward(self, initial, valid=None, *, max_revisions=None, force=False, after_revision=None,
                amend_decision=None):
        limit = self.limit if max_revisions is None else max_revisions
        if type(limit) is not int or not 0 <= limit <= self.limit:
            raise ValueError(f"max_revisions must be between 0 and {self.limit}")
        active = torch.ones_like(initial[..., 0], dtype=torch.bool) if valid is None else valid
        if active.shape != initial.shape[:2] or active.dtype != torch.bool:
            raise ValueError("Expected a Boolean validity mask per position")
        depth = torch.zeros_like(active, dtype=torch.long)
        selected = draft = initial
        drafts, decisions = [initial], []
        if limit:
            key, value = self.evidence(initial).chunk(2, dim=-1)
            mask = None
            if valid is not None:
                length = initial.size(1)
                causal = torch.ones(length, length, dtype=torch.bool, device=initial.device).tril()
                # A padded query with no valid prefix attends only to itself and is never selected.
                mask = (causal & valid[:, None, :]) | torch.eye(length, dtype=torch.bool, device=initial.device)

        for iteration in range(limit):
            regions = dict(zip(self.regions, draft.chunk(len(self.regions), dim=-1)))
            query = self.query(torch.cat((regions["reasoning"], regions["prediction"]), dim=-1))
            context = F.scaled_dot_product_attention(
                query[:, None], key[:, None], value[:, None],
                attn_mask=None if mask is None else mask[:, None], is_causal=mask is None,
            ).squeeze(1)
            mismatch = context - self.predict(regions["prediction"])
            review = torch.cat((regions["reasoning"], regions["subconscious"], regions["monitor"], mismatch), -1)
            suggestion, gate = self.review(review).chunk(2, -1)
            change = suggestion.tanh() * gate.sigmoid()
            decision = self.continue_head(change).squeeze(-1).float()
            if amend_decision is not None:
                decision = apply_reasoning_hook("amend_decision", amend_decision, decision, draft, valid, iteration)
            decisions.append(decision)
            if not force:
                active = active & (decision > 0)
            # In training, compute all possible exits to supervise the stop decision.
            # During inference a stopped position cannot resume or be overwritten.
            if not self.training and not active.any():
                break
            draft = draft + self.revise(change).to(draft.dtype)
            if after_revision is not None:
                draft = apply_reasoning_hook("after_revision", after_revision, draft, valid, iteration)
            depth = depth + active.long()
            selected = torch.where(active.unsqueeze(-1), draft, selected)
            drafts.append(draft)
        return selected, ReasoningTrace(tuple(drafts), tuple(decisions), depth)


def continuation_targets(costs, step_cost=0.01):
    """True when a later exit reduces token loss enough to pay for the extra passes."""
    with torch.no_grad():
        penalty = torch.arange(costs.size(-1), device=costs.device) * step_cost
        adjusted = costs + penalty
        best_later = adjusted[..., 1:].flip(-1).cummin(-1).values.flip(-1)
        return (best_later < adjusted[..., :-1]).float()


def reasoning_loss(trace, readout, targets, *, vocabulary=None, ignore_index=-100):
    """Only this post-forward objective sees labels. A stop cannot starve the revision path."""
    if trace is None or len(trace.drafts) < 2:
        return torch.zeros((), device=targets.device)
    valid = targets != ignore_index
    costs = []
    for draft in trace.drafts:
        logits = readout(draft, vocabulary).float()
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none", ignore_index=ignore_index)
        costs.append(loss.view_as(targets))
    costs = torch.stack(costs, -1)
    labels = continuation_targets(costs.detach())
    decisions = torch.stack(trace.continue_logits[:len(trace.drafts) - 1], -1)
    control = F.binary_cross_entropy_with_logits(decisions, labels, reduction="none")
    auxiliary = 0.25 * costs.mean(-1) + 0.05 * control.mean(-1)
    return (auxiliary * valid).sum() / valid.sum().clamp_min(1)
