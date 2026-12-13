"""Opt-in prediction-driven plasticity for the live last regional block.

The core remains immutable. A session can keep temporary edits, export a
consolidated overlay, or drop it and run the original network exactly.
"""
from dataclasses import dataclass, replace
import torch
from torch.nn import functional as F

from .custom import Event, REGIONS
from .subconscious import Synapses
from .verification import evidence, select_memory
from .subconscious_bridge import RegionalBridge, capture_mixed


def speech_groups(system, step):
    """Keep the two firing passes and incoming drive per token and group."""
    if getattr(system.optimizer, "group_control", None) is None:
        return None
    return torch.stack(step.group_signals(), -1)


def speech_eligibility(system, reading):
    """A token's presynaptic activity and response, before seeing its target."""
    if getattr(system.optimizer, "mode", "legacy") == "legacy":
        return None
    pre = F.normalize(reading.input_activity.float(), dim=-1)
    response = system.bridge.decode(reading.hidden[:, None].float())[:, 0]
    post = F.normalize(response, dim=-1)
    return (post[..., None]*pre.unsqueeze(-2)).flatten(0, 1)


def modulate_speech(writer, prior, proposal, rates, error, *, decision, commit, trace):
    """Apply the forecast's signed credit to earlier writes, never its new label.

    Live speech and differentiable sleep replay share this exact operation.
    Each batch item owns six independent traces and protection matrices.
    """
    if getattr(writer, "mode", "legacy") != "legacy":
        signed = error.detach().reshape(-1, 1).repeat_interleave(len(REGIONS), 0)
        proposal = writer.feedback(proposal, signed, trace=trace)
        if commit:
            # Score the unmodulated candidate first. Recompute the actual slow
            # commit from the original slow weights, without double promotion.
            proposal = writer.consolidate(replace(proposal, slow=prior.slow), decision)
    rate = rates.detach().reshape(-1, 1, 1).repeat_interleave(len(REGIONS), 0)
    return replace(proposal, fast=torch.lerp(prior.fast, proposal.fast, rate),
                   slow=torch.lerp(prior.slow, proposal.slow, rate))


@dataclass(frozen=True)
class Reading:
    input_activity: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    draft_logits: torch.Tensor | None = None
    groups: torch.Tensor | None = None


class RegionalLearner:
    """One independent context per batch row. Caller owns recurrent state."""
    def __init__(self, model, optimizer, *, layer=-1, inputs=12, outputs=8, vocabulary=None):
        if vocabulary is not None and not 0 < vocabulary <= len(model.tokens.weight):
            raise ValueError("Invalid active vocabulary")
        self.vocabulary = vocabulary
        self.model = model
        self.optimizer = optimizer
        self.layer = range(len(model.blocks))[layer]
        self.bridge = RegionalBridge.from_model(model,inputs=inputs,outputs=outputs)

    def empty(self,batch):
        return self.optimizer.empty(batch*len(REGIONS),self.bridge.outputs,self.bridge.inputs,
                                    device=self.bridge.input_basis.device)

    def edits(self, memory):
        if memory is None:
            return None
        # Fixed bound on the norm of each regional adapter. Preserve the
        # writer's relative strength, including the option to make tiny edits.
        w = memory.fast
        w = w/w.norm(dim=(-1,-2),keepdim=True).clamp_min(1.)
        return self.bridge.core_edits(w.reshape(-1,len(REGIONS),*w.shape[1:]),self.layer,.25)

    def read(self, token_ids, event, state, memory=None, *, valid=None, differentiable=False, **options):
        """Predict first. Sleep can opt into gradients through a replayed edit."""
        with torch.set_grad_enabled(differentiable and torch.is_grad_enabled()):
            if valid is None:
                valid = torch.ones_like(token_ids,dtype=torch.bool)
            step,mixed = capture_mixed(self.model,token_ids,event,state,layer=self.layer,
                                       core_edits=self.edits(memory),valid=valid,**options)
            rows = torch.arange(len(token_ids),device=token_ids.device)
            last = valid.sum(-1)-1
            if (last<0).any():
                raise ValueError("An observation cannot be empty")
            h = step.hidden[rows,last]
            activity = self.bridge.features(mixed[rows,last][:,None]).squeeze(1).float()
            logits = self.model.speech_logits(h,self.vocabulary).float()
            groups = speech_groups(self, step)
            return step,Reading(activity,h.float(),logits,
                                groups=None if groups is None else groups[rows,last])

    @torch.no_grad()
    def learn(self, memory, reading, next_token, *, consolidate=False, trace=None):
        """Only call once the next token has actually been observed.

        Project the observed-minus-expected speech embedding into each
        regional output basis. No query labels, gradients, or core writes.
        """
        if next_token.shape!=(len(reading.logits),):
            raise ValueError("One observed token per context is required")
        prob = reading.logits.softmax(-1)
        table = self.model.tokens.weight[:reading.logits.size(-1)]
        if ((next_token < 0) | (next_token >= len(table))).any():
            raise ValueError("Observed token outside active vocabulary")
        mismatch = table[next_token].float()-(prob.to(table.dtype) @ table).float()
        output = self.bridge.decode(mismatch[:,None]).squeeze(1)
        def code(x):
            flat = x.flatten(0,1).float()
            return F.normalize(flat,dim=-1).mul(2*flat.size(-1)**.5).tanh()
        cue, outcome = code(reading.input_activity), code(output)
        if trace is not None:
            trace.append((cue.detach().clone(), outcome.detach().clone()))
        options = {} if reading.groups is None else {"groups": reading.groups}
        changed,decision = self.optimizer.observe(memory, cue, outcome, **options)
        if consolidate:
            changed = self.optimizer.consolidate(changed,decision)
        return changed,decision

    def plastic_session(self, checker, space, domain, library=None):
        """Start an isolated hierarchy after fitting or loading this bridge's groups."""
        from .plastic_hierarchy import PlasticSession
        return PlasticSession(self, checker, space, domain, library)

    def experience_session(self, checker, space, domain, library=None, **options):
        """Start a monitored session with delayed credit for the writer."""
        from .experience_session import ExperienceSession
        return ExperienceSession(self, checker, space, domain, library, **options)

    def verified_update(self, observations, prior):
        """Return the approved memory and vote. Candidate state stays private."""
        if (self.optimizer is not getattr(self.model, "native_writer", None)
                or not hasattr(self.model, "verifier") or self.model.training):
            raise ValueError("Use a native verified model in evaluation mode")
        candidate, features = propose(self, observations, prior)
        return adjudicate(self, prior, candidate, features)


def make_reader(system, tok, prompts, *, differentiable=False, capture_draft=False):
    """Read from a fresh core state, optionally recording the pre-revision prediction."""
    from .language import _precision
    device = system.model.tokens.weight.device
    pad, bos = tok.token_to_id("<pad>"), tok.token_to_id("<bos>")
    enc = tok.encode_batch(prompts, add_special_tokens=False)
    rows = [torch.tensor([bos] + item.ids, dtype=torch.long) for item in enc]
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=pad).to(device)
    valid = ids.ne(pad)
    events = torch.full((len(rows),), Event.SPEECH, device=device)

    def read(memory):
        draft = None

        def record(initial, mask):
            nonlocal draft
            last = initial[torch.arange(len(mask), device=device), mask.sum(1) - 1]
            draft = system.model.speech_logits(last, system.vocabulary).float()
            return initial

        with _precision(device):
            _, reading = system.read(ids, events, system.model.initial_state(len(rows)), memory,
                                     valid=valid, handoff="direct", update_memory=False,
                                     before_reasoning=record if capture_draft else None,
                                     differentiable=differentiable)
        return replace(reading, draft_logits=draft) if capture_draft else reading
    return read


def _score(logits, token):
    return logits.float().log_softmax(-1).gather(1, token[:, None]).squeeze(1)


def apply_rates(prior, candidate, rates):
    """Scale edits per region or input group, keeping disabled regions intact.

    The remaining fields include per-output strategy and a shared counter.
    They advance together whenever any group in that region is enabled.
    """
    rows, _, inputs = prior.fast.shape
    if (rates.shape not in ((rows, 1, 1), (rows, 1, inputs))
            or not ((rates >= 0) & (rates <= 1)).all()):
        raise ValueError("Each region or input group needs a bounded update rate")
    enabled = rates.amax(-1, keepdim=True) > 0
    parts = []
    for i, (a, b) in enumerate(zip(prior.tensors(), candidate.tensors(), strict=True)):
        parts.append(torch.lerp(a, b, rates) if i < 2 else torch.where(enabled, b, a))
    return Synapses(*parts)


@torch.no_grad()
def propose(system, observations, prior, *, rates=None, trace=None):
    """Return (candidate, evidence) before voting. Only observations enter this path."""
    combined = getattr(observations, "compare_states", None)
    observations = tuple(observations)
    if len(observations) != 4:
        raise ValueError("Four speech observations are required")
    batch, extra = divmod(len(prior.fast), len(REGIONS))
    if extra or not batch or any(token.shape != (batch,) for _, token in observations):
        raise ValueError("Expected one token and six regional matrices per context")
    old = [v.clone() for v in prior.tensors()]
    candidate = prior
    options = {} if trace is None else {"trace": trace}
    with torch.autocast(device_type=prior.fast.device.type, enabled=False):
        for i, (read, token) in enumerate(observations):
            candidate, _ = system.learn(candidate, read(candidate), token, consolidate=i == 3,
                                        **options)

        if rates is not None:
            candidate = apply_rates(prior, candidate, rates)
        # Score the completed proposal on exactly the same prompts as the prior.
        # Intermediate online predictions would confound the paired comparison.
        def scores(memory):
            return torch.stack([_score(read(memory).logits, token)
                                for read, token in observations], dim=1)

        states = (prior, candidate, prior.reset_to_slow(), candidate.reset_to_slow())
        paired = combined(states) if combined is not None else tuple(map(scores, states))
        features = evidence(prior, candidate, *paired)
    if any(not torch.equal(a, b) for a, b in zip(old, prior.tensors(), strict=True)):
        raise RuntimeError("Proposal changed the original synapses")
    if features.shape != (batch, 64) or not torch.isfinite(features).all():
        raise RuntimeError("Invalid verifier evidence")
    return candidate, features


@torch.no_grad()
def adjudicate(system, prior, candidate, features):
    """Only acceptance releases an edit. Rejection and deferral both keep the prior."""
    with torch.autocast(device_type=features.device.type, enabled=False):
        review = system.model.verifier.review(features.float())
    flags = torch.stack((review.accept, review.reject, review.defer), dim=-1)
    if (flags.dtype != torch.bool or flags.shape != (len(features), 3)
            or not (flags.sum(-1) == 1).all() or not torch.isfinite(review.probabilities).all()):
        raise RuntimeError("Invalid verifier decision")
    selected = select_memory(prior, candidate, review.accept)
    # Check every synapse field, including traces and retention, for each branch.
    mask = review.accept.repeat_interleave(len(REGIONS))
    for result, old, new in zip(selected.tensors(), prior.tensors(), candidate.tensors(), strict=True):
        if not torch.equal(result[mask], new[mask]) or not torch.equal(result[~mask], old[~mask]):
            raise RuntimeError("Partial regional commit or rollback")
    return selected, review
