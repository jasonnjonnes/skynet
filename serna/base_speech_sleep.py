"""Explicit sleep on supplied text, with two separate supervision signals.

The shared writer learns from the likelihood of *later* tokens after replaying
earlier writes. The verifier's token head learns whether each original forecast
matched its observed token. Neither objective uses generated text as a label.
"""
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .base_language import _StudyRows
from .continual_language import _replay, _speech_start, _study_stream
from .subconscious_regional import modulate_speech
from .verifier_speech import teach


def _boundary(system, support):
    """Leave at least one real observation on either side of a reset."""
    return support // 2 if hasattr(system.optimizer, "carry") else 0


@torch.no_grad()
def _record(base, row, support, pairs):
    """Keep only causal support events. The suffix contributes no writer inputs."""
    verifier = base.net.verifier
    cues, rates, inputs, tags = [], [], [], []

    def observe(_, args, kwargs):
        if len(cues) < support:
            groups = kwargs.get("groups")
            if groups is None and getattr(base.net.writer, "group_control", None) is not None:
                raise RuntimeError("Missing causal speech group signals")
            cues.append((args[1].detach(), args[2].detach(),
                         None if groups is None else groups.detach()))

    def assess(*args, **kwargs):
        result = verifier.assess(*args, **kwargs)
        if len(rates) < support:
            rates.append((result.rates.detach(), result.error.detach()))
        return result

    advisor = SimpleNamespace(initial=verifier.initial, predict=verifier.predict, assess=assess)
    writer = base.net.writer.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        # Never carry between documents or independent batch items. A boundary
        # within support resets the verifier and regional state. The preceding
        # token supplies the next causal input and is never counted twice.
        cut = _boundary(base.system, support)
        initial = None
        if cut:
            early, _ = _study_stream(base.system, row[None, :cut+1], advisor,
                                     training_pairs=pairs, forecast_tags=tags)
            initial = base.net.writer.carry(early)
        _study_stream(base.system, row[None, cut:], advisor, initial=initial,
                      training_pairs=pairs, forecast_tags=tags, causal_inputs=inputs,
                      commit_at=support-cut if cut else None)
    finally:
        writer.remove()
    if len(cues) != support or len(rates) != support or not inputs:
        raise RuntimeError("Missing causal writer observations")
    trace = []
    for (x, y, groups), (rate, error), tag in zip(cues, rates, tags[:support], strict=True):
        record = (x, y, rate, error, tag)
        trace.append(record if groups is None else (*record, groups))
    return inputs[0], trace


def _unroll(system, traces):
    """Differentiate through the actual policy, including its slow commit."""
    memory = _speech_start(system, len(traces))
    cut = _boundary(system, len(traces[0]))
    for i, events in enumerate(zip(*traces, strict=True), 1):
        if cut and i == cut+1:
            # Keep the gradient through compression and subsequent learning.
            memory = system.optimizer.carry(memory)
        cues, outcomes, rates, errors, tags, *extra = zip(*events, strict=True)
        options = {}
        if extra:
            signals, = extra
            options["groups"] = torch.cat(signals)
        cue, outcome = torch.cat(cues), torch.cat(outcomes)
        tag = torch.cat(tags) if tags[0] is not None else None
        proposal, decision = system.optimizer(memory, cue, outcome, **options)
        local = i-cut if i > cut else i
        commit = local % 4 == 0 or i in (cut, len(traces[0]))
        if commit:
            proposal = system.optimizer.consolidate(proposal, decision)
        memory = modulate_speech(system.optimizer, memory, proposal, torch.cat(rates),
                                 torch.cat(errors), decision=decision, commit=commit, trace=tag)
    return memory


def _loss(system, inputs, targets, memory):
    # Inputs to the final block come from a frozen causal pass. The logits at
    # position i predict the token at i+1. Earlier suffix words are legitimate
    # language context, never optimization targets for another writer step.
    scores = _replay(system, inputs, memory)[:, -targets.shape[1]:]
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="sum")


@torch.enable_grad()
def speech_sleep(base, texts, *, length=32, batch=4):
    """One writer optimizer step and token-head calibration. No automatic save."""
    rows = _StudyRows(base, texts, length, batch)
    return _sleep_rows(base, rows, batch)


@torch.enable_grad()
def _sleep_rows(base, rows, batch):
    system, writer, verifier = base.system, base.net.writer, base.net.verifier
    if (system.optimizer is not writer or writer is not base.core.native_writer
            or base.core.training or any(p.requires_grad for p in base.core.parameters())):
        raise ValueError("Speech sleep needs the frozen base and shared writer")
    # A single-token tail still supplies a genuine calibration example.
    later = sum((len(row) - 1) // 2 for row in rows)
    if not later:
        raise ValueError("Need at least two observed tokens in a window for delayed writer credit")
    parameters = list(writer.parameters())
    changed = [*parameters, *verifier.token.parameters()]
    before = [p.detach().clone() for p in changed]
    steps = verifier.token_steps.clone()
    retained = [(p, p.requires_grad, p.grad) for p in changed]
    opt = torch.optim.AdamW(parameters, lr=.0003, weight_decay=0.)
    pairs = []
    reset_targets = 0
    totals = torch.zeros(3, device=rows.device)
    try:
        for param in changed:
            param.grad = None
        writer.requires_grad_(True)
        for group in rows.split(batch):
            n = group.size(1) - 1
            support = n - n // 2
            if _boundary(system, support):
                reset_targets += (n-support)*len(group)
            recorded = [_record(base, row, support, pairs) for row in group]
            if support == n:
                continue
            frozen, traces = zip(*recorded, strict=True)
            inputs = torch.cat(frozen)
            memory = _unroll(system, traces)
            targets = group[:, 1 + support:]
            with torch.no_grad():
                raw = _loss(system, inputs, targets, system.empty(len(group)))
            fast = _loss(system, inputs, targets, memory)
            slow = _loss(system, inputs, targets, replace(memory, fast=memory.slow))
            totals += torch.stack((raw, fast, slow)).detach()
            ((fast + slow) / (2 * later)).backward()
        if not totals.isfinite().all() or len(pairs) != rows.tokens:
            raise FloatingPointError("Invalid speech sleep observations")
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt.step()
        teach(verifier, pairs)
        if not all(p.isfinite().all() for p in changed):
            raise FloatingPointError("Nonfinite speech sleep update")
    except BaseException:
        with torch.no_grad():
            for p, value in zip(changed, before, strict=True):
                p.copy_(value)
            verifier.token_steps.copy_(steps)
        raise
    finally:
        for p, mode, grad in retained:
            p.requires_grad_(mode)
            p.grad = grad
    counts = [int((p.detach() != value).sum()) for p, value in zip(changed, before, strict=True)]
    return dict(**rows.counts(), method="delayed_speech_replay", writer_steps=1,
                **({"post_reset_targets": reset_targets} if hasattr(writer, "carry") else {}),
                writer_targets=later, writer_grad_norm=float(norm), verifier_targets=len(pairs),
                verifier_steps=int(verifier.token_steps - steps),
                writer_changed=sum(counts[:len(parameters)]), token_head_changed=sum(counts[len(parameters):]),
                study_nll_before_step=dict(zip(("unedited", "fast", "slow"), (totals/later).tolist())))
