"""Causal language training across consecutive parts of the same observation."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F

from .custom import Event
from .reasoning import ReasoningTrace, reasoning_loss


@dataclass
class Sequence:
    hidden: torch.Tensor
    regulation: torch.Tensor
    activity: torch.Tensor
    reasoning: ReasoningTrace
    prediction_error: torch.Tensor
    transitions: torch.Tensor


def consecutive(model, inputs, valid, event_length, event_bank=None, domain=None):
    """Carry differentiable state inside each row. Never reuse it across batches.

    Each boundary can see only the completed prefix. The target latent is used
    exclusively for a loss after observing the next event. Windows have right
    padding so a partial event can never feed another supervised position.
    """
    if event_length < 1 or valid.shape != inputs.shape:
        raise ValueError("Expected a positive event length and matching validity mask")
    event = torch.full(inputs.shape[:1], Event.SPEECH, device=inputs.device)
    state = model.initial_state(len(inputs))
    chunks, masks = inputs.split(event_length, 1), valid.split(event_length, 1)
    steps = []
    error = state.expected.new_zeros(())
    count = valid.new_zeros((), dtype=torch.long)
    regulation = error
    for i, (tokens, mask) in enumerate(zip(chunks, masks)):
        step = model.observe(tokens, event, state, valid=mask, update_memory=i + 1 < len(chunks),
                             handoff="auto" if i else "direct")
        if i:
            # Targets only score the previous prediction. They never feed
            # the previous state, action selection or memory write.
            if event_bank is None:
                active = mask.any(1)
                mismatch = 1. - F.cosine_similarity(state.expected, step.observed_latent.detach(), dim=-1)
                loss, transitions = (mismatch * active).sum(), active.sum()
            else:
                loss, transitions = event_bank.loss(state.expected, tokens, mask, domain)
            error = error + loss
            count = count + transitions
        regulation = regulation + step.routing_loss * mask.sum()
        steps.append(step)
        state = step.state
    traces = [s.reasoning for s in steps]
    # Training computes every counterfactual draft regardless of the exit gate.
    def combine(field):
        sequences = [getattr(trace, field) for trace in traces]
        return tuple(torch.cat(parts, 1) for parts in zip(*sequences, strict=True))

    trace = ReasoningTrace(combine("drafts"), combine("continue_logits"),
                           torch.cat([t.depth for t in traces], 1))
    return Sequence(torch.cat([s.hidden for s in steps], 1), regulation / valid.sum().clamp_min(1),
                    torch.cat([s.activity for s in steps], 1), trace, error, count)


def event_objective(model, inputs, targets, vocab, pad, event_length, event_bank=None, domain=None):
    sequence = consecutive(model, inputs, inputs.ne(pad), event_length, event_bank, domain)
    logits = model.speech_logits(sequence.hidden, vocab).float()
    review = reasoning_loss(sequence.reasoning, model.speech_logits, targets,
                            vocabulary=vocab, ignore_index=pad)
    return logits, review, sequence
