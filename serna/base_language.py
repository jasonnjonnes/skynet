"""Explicit study of supplied text on the active Serena base.

Study reads the supplied observations only. Hybrid writers transfer their
consolidated synapses directly. Legacy checkpoints retain the local gradient
control. The separate pretraining path uses ordinary backpropagation.
"""
from dataclasses import replace
from itertools import groupby
import math

import torch
from torch.nn import functional as F

from .continual_language import _study_stream
from .core_consolidation import ALLOWED_REGIONS, propose_core
from .hybrid_core import direct_writer, speech_synapses
from .language import _logits, _precision
from .language_consolidation import _learn


class _StudyRows:
    """One stream of unpadded windows shared by online reading and replay."""

    @classmethod
    def from_training(cls, batch, pad):
        rows = cls.__new__(cls)
        rows.device = batch.device
        rows.rows = [r[r != pad] for r in batch[:4, :33]]
        rows.documents = len(rows.rows)
        rows.tokens = sum(len(r)-1 for r in rows.rows)
        return rows

    def __init__(self, base, texts, length, batch):
        if any(type(n) is not int or n < 1 for n in (length, batch)):
            raise ValueError("Expected a positive window length and batch size")
        if base.system.model is not base.core or torch.is_inference_mode_enabled():
            raise ValueError("Study requires the active regional core outside inference mode")
        self.device = base.core.tokens.weight.device
        self.rows = []
        self.tokens = self.documents = 0
        tok = base.tokenizer
        bos = tok.token_to_id("<bos>")
        for text in ([texts] if isinstance(texts, str) else texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Provide nonempty study texts")
            ids = [bos, *tok.encode(text, add_special_tokens=False).ids]
            if len(ids) == 1 or any(type(i) is not int or not 0 <= i < base.system.vocabulary
                                    for i in ids):
                raise ValueError("Missing or invalid study tokens")
            # One token of overlap supplies the next window's initial context.
            # Every observed token is a target exactly once, including tails.
            row = torch.tensor(ids, device=self.device)
            self.rows.extend(row[i:i+length+1] for i in range(0, len(ids)-1, length))
            self.tokens += len(ids)-1
            self.documents += 1
        if not self.tokens:
            raise ValueError("Provide nonempty study texts")

    def __iter__(self):
        return iter(self.rows)

    def split(self, batch):
        # Cache and local gradient replay need identical minibatch boundaries.
        result = []
        for _, group in groupby(self.rows, key=len):
            group = list(group)
            result.extend(torch.stack(group[i:i+batch]) for i in range(0, len(group), batch))
        return result

    def counts(self):
        return dict(documents=self.documents, windows=len(self.rows), tokens=self.tokens)


def _commit(base, edit, *, speech_history=None):
    if edit.size:
        edit.apply(base.core)
    try:
        if edit.size:
            base.refresh()
        if speech_history is not None:
            # remember() validates the proposed profile before publishing.
            # Failure leaves the prior profile and core as one consistent pair.
            base.net.writer.remember(speech_history, "speech")
    except BaseException:
        if edit.size:
            edit.undo(base.core)
            base.refresh()
        raise


def _differences(a, b):
    """Count coordinates where the rounded guided and replay edits differ."""
    keys = torch.cat([p.rows*p.width+p.cols for p in (a,b)])
    values = torch.cat([a.after.double()-a.before, b.before.double()-b.after])
    unique, index = keys.unique(return_inverse=True)
    net = values.new_zeros(len(unique)).index_add_(0, index, values)
    return int(net.count_nonzero())


@torch.no_grad()
def _direct_text(base, rows, per_region, teacher_delta, teacher_history):
    """Materialize only the writer's slow matrices through the native bridge."""
    system = base.system
    if system.optimizer is not base.net.writer:
        raise ValueError("Speech study requires the shared writer")
    learned, metrics = _study_stream(system, rows, base.net.verifier, initial=teacher_history)
    slow = learned.slow
    if teacher_delta is not None:
        # The correction describes only the delayed credit attributable to
        # the sealed forecast. Its observed continuation was in rows already.
        if (teacher_delta.shape != slow.shape or teacher_delta.device != slow.device
                or teacher_delta.dtype != slow.dtype or not teacher_delta.isfinite().all()):
            raise ValueError("Incompatible teacher feedback")
        slow = slow + teacher_delta
    memory = replace(system.empty(1), slow=speech_synapses(system, slow))
    edit = propose_core(system, memory, ALLOWED_REGIONS, per_region=per_region)
    _commit(base, edit, speech_history=learned if hasattr(system.optimizer, "remember") else None)
    return dict(**rows.counts(), method="direct_writer", writer=system.optimizer.mode,
                parameter=f"blocks.{edit.layer}.output.weight", regions=list(ALLOWED_REGIONS),
                changed=edit.size, verifier=metrics, delayed_feedback=teacher_delta is not None,
                max_change=float((edit.after-edit.before).abs().max()) if edit.size else 0.)


def learn_text(base, texts, *, length=32, batch=4, per_region=4096, _teacher_delta=None,
               _teacher_history=None):
    """Fold a writer-guided language update into the live final projection.

    The neural verifier forecasts before seeing each target, then modulates
    the writer's updates. The direct writer supplies their direction. Forecast
    accuracy describes the study stream only. Writer and verifier parameters
    remain unchanged during this operation.
    """
    if type(per_region) is not int or per_region < 1:
        raise ValueError("Expected a positive coordinate budget per region")
    rows = _StudyRows(base, texts, length, batch)
    if direct_writer(base.net.writer):
        return _direct_text(base, rows, per_region, _teacher_delta, _teacher_history)
    if _teacher_delta is not None or _teacher_history is not None:
        raise ValueError("Delayed synaptic feedback requires a direct writer")
    proposals, metrics = _learn(base.system, base.net.writer, base.net.verifier,
                                rows, batch, per_region)
    guided = proposals["guided"]
    report = dict(**rows.counts(), method="writer_guided_local_replay",
                  parameter=f"blocks.{guided.layer}.output.weight",
                  regions=list(ALLOWED_REGIONS), changed=guided.size,
                  guided_vs_replay=_differences(guided, proposals["replay"]),
                  verifier=metrics)
    _commit(base, guided)
    return report


def pretrain_text(base, texts, *, length=32, batch=4, lr=.001, budget=16384, names=None):
    """Take one sparse SGD step on the supplied next-token observations.

    This optional path bypasses the writer. All floating weights are eligible
    unless names restricts training. Only tensors on the speech computation
    graph receive gradients. The sparse commit does not reduce gradient RAM.
    """
    if (type(budget) is not int or budget < 1 or type(lr) not in (float, int)
            or not math.isfinite(lr) or lr <= 0):
        raise ValueError("Expected positive budget and learning rate")
    rows = _StudyRows(base, texts, length, batch)
    retained = [(p, p.grad) for p in base.core.parameters() if p.grad is not None]
    with base.editor.gradients(names) as core:
        core.zero_grad(set_to_none=True)
        try:
            nll = 0.
            for window in rows.split(batch):
                with _precision(rows.device):
                    logits = _logits(core, window[:, :-1], base.system.vocabulary)
                    loss = F.cross_entropy(logits.flatten(0,1), window[:, 1:].flatten(),
                                           reduction="sum") / rows.tokens
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite language loss")
                loss.backward()
                nll += loss.detach().item()
            edit = base.editor.propose_from_gradients(budget=budget, lr=lr)
            reached = sum(p.numel() for p in core.parameters() if p.grad is not None)
        finally:
            core.zero_grad(set_to_none=True)
            for p, grad in retained:
                p.grad = grad
    _commit(base, edit)
    return dict(**rows.counts(), method="next_token_backprop", nll=nll, changed=edit.size,
                parameters_with_gradients=reached, tensors_changed=len(edit.changes))
