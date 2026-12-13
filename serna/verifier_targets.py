"""Supervision measured on disjoint practice probes, outside the learner."""
import torch


@torch.no_grad()
def targets(before, after, slow_before, slow_after, truth, x, history, q):
    """Return pre-observation [B,T,3] and post-update [B,3] labels.

    The caller reserves independent practice probes q and their signed effects
    truth. Evaluate the full learner and its slow-only memory on exactly these
    probes before and after the same observation block. Positive logits predict
    a flip. An answer is correct only when every effect bit is correct.

    Pre labels, in order:
      * Familiarity is the largest fraction of matching bits against one
        earlier input, or zero for empty history. The T simultaneous inputs
        do not make one another familiar.
      * Uncertainty is the pre-update whole-answer error rate on the closest
        ceil(Q/8) probe inputs by Hamming distance, including all boundary ties.
      * Learning potential is the fraction of that same neighborhood changing
        from incorrect to correct. This measures local gains following the
        entire block. It does not isolate an individual input's causal effect.

    Post labels, in order:
      * Update gain indicates a strict net increase in full correct answers.
      * Retention risk is the fraction of previously correct slow-only answers
        lost. With no prior successes there is nothing to lose, yielding zero.
      * Consolidation value indicates a strict net increase in slow-only
        correct answers. This is an immediate reset proxy for durability.

    Only the labels use probe results. No supervised grade is a forward input
    to the verifier, and no gradient reaches the measured models.
    """
    logits = (before, after, slow_before, slow_after)
    signed = (truth, x, history, q)
    if (truth.ndim != 3 or not truth.numel() or q.shape != truth.shape
            or any(t.shape != truth.shape for t in logits)
            or any(t.ndim != 3 or t.shape[::2] != truth.shape[::2] for t in (x, history))
            or not x.size(1) or any(t.device != truth.device for t in (*logits, *signed))):
        raise ValueError("Expected aligned batches of observations and practice probes")
    if not torch.stack([t.isfinite().all() for t in logits]).all():
        raise FloatingPointError("Nonfinite practice forecasts")
    if not torch.stack([((t == -1) | (t == 1)).all() for t in signed]).all():
        raise ValueError("Expected signed inputs and effect targets")

    correct, updated, stored, consolidated = (
        ((scores > 0) == (truth > 0)).all(-1) for scores in logits)
    if history.size(1):
        matching = x[:, :, None] == history[:, None]
        familiarity = matching.float().mean(-1).amax(-1)
    else:
        familiarity = torch.zeros(x.shape[:2], device=x.device, dtype=torch.float32)
    distances = (x[:, :, None] != q[:, None]).sum(-1)
    k = (q.size(1)+7)//8
    threshold = distances.topk(k, largest=False).values[..., -1:]
    nearby = distances <= threshold
    count = nearby.sum(-1)

    def local_rate(event):
        return (nearby & event[:, None]).sum(-1).float() / count

    pre = torch.stack((familiarity, local_rate(~correct), local_rate(~correct & updated)), -1)
    gain = updated.sum(1) > correct.sum(1)
    risk = (stored & ~consolidated).sum(1).float() / stored.sum(1).clamp_min(1)
    durable = consolidated.sum(1) > stored.sum(1)
    post = torch.stack((gain.float(), risk, durable.float()), -1)
    return pre, post
