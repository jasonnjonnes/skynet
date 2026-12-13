"""Translate plastic synapses to Serena's native projection matrices."""
from dataclasses import replace

import torch

from .core_consolidation import MAX_CHANGE


def direct_writer(writer):
    return getattr(writer, "mode", None) in ("fixed", "neural", "hybrid")


@torch.no_grad()
def speech_synapses(system, slow):
    """Shrink each oversized proposal uniformly before coordinate selection.

    Clamping every high-value coordinate separately can erase differences
    in magnitude due to a delayed correction. Keep the adapter's own scaling
    and never amplify a small or zero proposal.
    """
    adapter, scale = system.edits(replace(system.empty(1), fast=slow))[system.layer]
    bridge = system.bridge
    matrices = adapter.matrices[0]
    residual = bridge.output_basis @ matrices @ bridge.input_basis.mT
    peak = residual.abs().amax((-1, -2), keepdim=True) * scale[0]
    return matrices * (MAX_CHANGE / peak.clamp_min(MAX_CHANGE))


@torch.no_grad()
def forecast_delta(coach, writer, episodes, *, guided, replay_mix=None, capture_live=None):
    """Ask the active writer for a durable residual in native coordinates.

    Each stream gets private fast/slow matrices from the predictor's incoming
    channels to the fixed signed output axes. The writer sees only activity
    and observed-minus-predicted outcomes. Independent checks never become
    cues or outcomes here. During replay, their aggregate practice signals
    can influence the learned per-output sensitivity. Only the caller of a
    single live step may stage its state for a later successful commitment.
    """
    if capture_live is not None and (replay_mix is not None or len(episodes) != 1):
        raise ValueError("Cannot stage predictor history from replay")
    if replay_mix is None:
        replay_mix = "stream"
    if replay_mix not in ("stream", "lesson", "half", "current") or not episodes:
        raise ValueError("Expected a replay policy and at least one lesson")
    if replay_mix == "current":
        episodes = episodes[-1:]
    change = torch.zeros_like(coach.stability)
    total = 0
    # Historical lessons and a new inquiry can have different lengths.
    for index, episode in enumerate(episodes):
        x = episode["x"]
        activity = coach.features(x)
        # Use a single scale per stream so the slow matrices can be mapped
        # back to real projection units without mixing input coordinates.
        scale = activity.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1.e-6)
        cues = (activity / scale).clamp(-3., 3.)
        # Native target amplitude is 1/8, as in the original forecast path.
        # Historical episodes may contain bootstrapped predictions from
        # a different writer. Replay the observed transition instead.
        if getattr(writer, "observed_targets_only", False) and "y" in episode:
            target = -x*episode["y"]
        else:
            target = episode["signs"]
        residual = (target - 8 * coach.raw(x)).clamp(-1., 1.)
        memory = writer.empty(len(x), coach.bits, cues.size(-1), device=coach.device)
        if hasattr(writer, "prime"):
            memory = writer.prime(memory, "predictor")
        for i, (cue, error) in enumerate(zip(cues.unbind(1), residual.unbind(1), strict=True), 1):
            memory, decision = writer.observe(memory, cue, error)
            if i % 4 == 0 or i == x.size(1):
                memory = writer.consolidate(memory, decision)

        # Convert the writer's local slope to native projection units.
        delta = memory.slow * (getattr(writer, "prediction_scale", .5) / 8.) / scale
        if guided:
            if writer.mode != "fixed":
                gate = coach.policy(episode["signals"]).sigmoid()
                delta = delta * (.4 + gate)
            delta = delta / (1. + coach.stability)
        weight = len(x) if replay_mix == "stream" else 1
        if replay_mix == "half" and index == len(episodes)-1:
            weight = max(index, 1)
        change.add_(delta.sum(0), alpha=weight / len(x))
        total += weight
    if capture_live is not None:
        capture_live(memory)
    return change / total
