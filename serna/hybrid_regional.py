"""Bounded regional sleep writes from experienced outcomes alone.

The learner can train on practice feedback in the outer loop. The proposal
itself uses the same frozen writer as online observations, without passing
the gradient of a hidden representation to the core.
"""
from collections import Counter
import math

import torch
from torch.nn import functional as F

from .base_plasticity import FullCoreEditor
from .custom import REGIONS
from .wide_plasticity import _directions, _layout, _score


@torch.no_grad()
def _regional_memory(net, current, events):
    encoder = net.encoder
    system = encoder.system
    x, actual, predicted = [torch.cat(values, 1).flatten(0, 1)
                            for values in zip(*events, strict=True)]
    def index(states):
        return ((states > 0).long() << torch.arange(net.bits, device=x.device)).sum(-1)
    def code(row):
        return (F.normalize(row.float(), dim=-1)*2/math.sqrt(row.size(-1))).tanh()
    # Prefer mismatches. Reapply them in observation order. An all-correct
    # batch needs no corrective wide edit. Do not force a write in that case.
    count = (actual != predicted).sum(-1)
    ids = count.argsort(descending=True, stable=True)[:16]
    ids = ids[count[ids] > 0].sort().values
    memory = system.empty(1)
    if not len(ids):
        return memory, 0
    cues = code(current.activity[index(x[ids])])
    residual = encoder.inputs[index(actual[ids])] - encoder.inputs[index(predicted[ids])]
    outcomes = code(system.bridge.decode(residual.float())[:, 0])
    for i, (cue, outcome) in enumerate(zip(cues, outcomes, strict=True), 1):
        memory, decision = net.writer.observe(memory, cue, outcome)
        if i % 4 == 0 or i == len(ids):
            memory = net.writer.consolidate(memory, decision)
    return memory, len(ids)


@torch.no_grad()
def regional_proposal(net, current, events, *, paths):
    if not events or type(paths) is not int or paths < 1:
        raise ValueError("Need observed transitions and a positive path budget")
    system = net.encoder.system
    memory, observations = _regional_memory(net, current, events)
    model = system.model
    depth, width, groups, hidden = _layout(model)
    updates = {}
    # Map each learned low-rank direction to an active set of neurons.
    # Rank by local activation. Associate their outgoing columns with the
    # writer's signed output, without differentiating the gate or value path.
    for r, x, y, gain in _directions(system, memory, range(len(REGIONS)), width):
        for layer, block in enumerate(model.blocks):
            _, value, gate, _ = _score(block, r*groups, groups, width, hidden, x, y)
            response = (value*gate).tanh()
            chosen = response.abs().topk(min(paths, len(response))).indices
            strength = response[chosen].cpu().double()*gain / depth
            indices = chosen.cpu()
            for group in (indices//hidden).unique().tolist():
                mask = indices//hidden == group
                cols = (indices[mask] % hidden)[None, :]
                key = f"blocks.{layer}.skills.{r*groups + group}.2.weight"
                ids = torch.arange(width)[:, None]*hidden + cols
                delta = y[:, None]*strength[mask][None, :]
                updates[key] = ids.flatten(), delta.flatten()
    patch = FullCoreEditor(model).propose(updates)
    counts = Counter()
    for row in patch.changes:
        counts[REGIONS[int(row.name.split(".")[3])//groups]] += len(row.indices)
    return patch, dict(method="observed_residual", observations=observations,
                       by_region=dict(counts), eligible_regions=list(REGIONS))
