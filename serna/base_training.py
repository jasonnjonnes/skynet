"""Keep shared feedback heads with the language trainer's intermediate checkpoints."""
import torch
from safetensors.torch import load_file

from .base import _save_tensors
from .base_language import _StudyRows
from .base_speech_sleep import _sleep_rows
from .subconscious import effect
from .writer_replay import ReplayBatch


@torch.enable_grad()
def rehearse_lessons(base, pending):
    """Give the shared writer credit on later practice checks for real observations.

    The input sequences can come from an inquiry, an external teacher, or a
    supplied lesson. Replay only committed episodes. No development exam is read.
    """
    net, table = base.net, base.table
    episodes = list(net.foundation.replay)[-pending:]
    if not 1 <= pending <= 3 or len(episodes) != pending:
        raise ValueError("Incomplete pending practice history")
    base.opt.zero_grad(set_to_none=True)
    total, decisions = 0., 0
    for item in episodes:
        x, y = item["x"], item["y"]
        # Recreate the local writer state before each actual observation.
        # The delayed targets never enter observe() or the choice mechanism.
        state = net.empty(len(x))
        for i in range(x.size(1)):
            a, b = x[:, i:i+1], y[:, i:i+1]
            with torch.no_grad():
                prior = state.memory.detached()
                cue = net.cues(a, table, state.context)[:, 0]
                probes = net.cues(item["probes"], table, state.context)
                state, _ = net.observe(state, a, b, table)
            record = ReplayBatch(prior, cue, effect(a, b)[:, 0], probes,
                                 item["correct"], cue.new_ones(len(x)))
            loss = record.loss(net.writer) / (pending * x.size(1))
            loss.backward()
            total += loss.detach()
            decisions += len(x)
    norm = torch.nn.utils.clip_grad_norm_(net.writer.parameters(), 1., error_if_nonfinite=True)
    base.opt.step()
    for item in episodes:
        if "credit" in item:
            net.foundation.reinforce(item["signals"], item["credit"])
    return dict(lessons=pending, decisions=decisions, loss=float(total), grad_norm=float(norm))


def _feedback(base):
    return {k: v for k, v in base.net.state_dict().items()
            if k.startswith(("writer.", "verifier.token.", "transfer.")) or k == "verifier.token_steps"}


def save_feedback(base, directory):
    _save_tensors(_feedback(base), directory / "feedback.safetensors")


@torch.no_grad()
def restore_feedback(base, directory):
    saved = load_file(directory / "feedback.safetensors")
    active = _feedback(base)
    if saved.keys() != active.keys() or any(v.shape != active[k].shape or
            v.dtype != active[k].dtype or not v.isfinite().all() for k, v in saved.items()):
        raise ValueError("Incomplete shared feedback state")
    for key, value in active.items():
        value.copy_(saved[key])


def review_training(base, batch, pad):
    # Exact tokens already presented to the trainer. No validation documents,
    # generated continuations or padding. Limit replay cost on the desktop GPU.
    rows = _StudyRows.from_training(batch, pad)
    if not any(len(row) >= 3 for row in rows):
        return dict(writer_steps=0, reason="Insufficient later observations for feedback")
    core = base.core
    flags = [(p, p.requires_grad) for p in core.parameters()]
    modes = [(m, m.training) for m in core.modules()]
    try:
        core.eval().requires_grad_(False)
        return _sleep_rows(base, rows, 4)
    finally:
        for p, enabled in flags:
            p.requires_grad_(enabled)
        for module, training in modes:
            module.training = training
