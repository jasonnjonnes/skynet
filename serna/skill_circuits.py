"""Local groups of cooperating sensory weights and advisory recall strength.

The support-only matching pursuit is a programmed inductive bias. Neural
coefficients modulate how much the inferred group changes the writer's draft.
Gradients are only needed for learning this policy during practice.
"""
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .subconscious import effect


@torch.no_grad()
def cooperation(cues, outcomes, limit=4):
    """Recruit directions by their remaining predictive value, per output.

    Orthogonalize each recruited channel against the previous ones. Keep
    the change of basis so a group can be stored as ordinary slow weights.
    There are no task names, sensor assignments or Boolean templates here.
    """
    batch,n,width = cues.shape
    target = outcomes.mT
    coefficients = target.new_zeros(*target.shape[:2],width)
    coefficients[...,0] = target.mean(-1)
    residual = target-coefficients[...,:1]
    orthogonal = []
    errors = []
    centered = cues-cues.mean(1,keepdim=True)
    energy = centered.square().sum(1)[:,None,:]
    for _ in range(min(limit,n-2,width-1)):
        affinity = (residual @ centered).abs()/energy.clamp_min(1.).sqrt()
        index = affinity.argmax(-1,keepdim=True)
        coef = torch.zeros_like(coefficients).scatter_(-1,index,1.)
        coef[...,0] -= cues.mean(1).gather(1,index.squeeze(-1))
        direction = coef @ cues.mT
        for basis,vector in orthogonal:
            projection = (direction*basis).sum(-1,keepdim=True)
            direction = direction - projection*basis
            coef = coef - projection*vector
        magnitude = direction.norm(dim=-1,keepdim=True)
        norm = magnitude.clamp_min(1e-5)
        direction,coef = direction/norm,coef/norm
        step = (residual*direction).sum(-1,keepdim=True)
        # Reject near-collinear channels and small, noisy refinements.
        keep = (magnitude>0.30*n**.5) & (step.abs()>.15*n**.5)
        basis = direction*keep
        orthogonal.append((basis,coef*keep))
        coefficients = coefficients + step*coef*keep
        residual = residual-step*basis
        energy = (energy-(basis@centered).square()).clamp_min(0.)
        errors.append(residual.square().mean(-1))
    return coefficients,errors[0],errors[-1]


class SkillCircuits(nn.Module):
    def __init__(self):
        super().__init__()
        self.group = nn.Linear(10,2)
        self.recall = nn.Linear(9,1)
        for p in self.parameters():
            nn.init.zeros_(p)

    def compose(self, net, memory, trace, table, feedback):
        n = trace.x.size(1)
        if n < 8:
            return memory
        with torch.no_grad():
            cues = net.cues(trace.x,table,torch.zeros_like(feedback))
            outcomes = effect(trace.x,trace.y)
            group, single, residual = cooperation(cues,outcomes)
            benefit = (single-residual).clamp_min(0.)
            margin = (group@cues.mT)*outcomes.mT
            reliability = (margin>0).float().mean(-1)
            novel = (benefit>.10) & (single>.05)
            draft = ((memory.fast@cues.mT)*outcomes.mT>0).float().mean(-1)
            signals = torch.stack([single,residual,benefit,reliability,draft,
                      margin.mean(-1),margin.amin(-1).tanh(),outcomes.mean(1).abs(),
                      memory.protection.mean(-1),feedback[:,3:4].expand_as(single)],-1)
            # A small sample can support several equally good interpolants.
            evidence = min((n-8)/4.,3.) - 1.5 + 2*benefit - 5*residual
        gates = (self.group(signals) + evidence[...,None]).sigmoid()*novel[...,None]
        fast,slow = gates.split(1,-1)
        # Both paths are proposals. The stored library is never mutated here.
        return replace(memory,fast=torch.lerp(memory.fast,3*group,fast),
                       slow=torch.lerp(memory.slow,3*group,slow))

    def trust(self, features, prior):
        return (prior+self.recall(features.detach()).squeeze(-1)).sigmoid()


def gate_loss(state, draft, assisted, targets):
    """Independent feedback for the contribution made by recalled weights."""
    hit = state.retrieval
    if hit is None or hit.strength is None:
        return draft.new_zeros(())
    with torch.no_grad():
        change = (F.logsigmoid(assisted*targets)-F.logsigmoid(draft*targets)).mean(1)
        weight = (8*change.abs()).clamp_max(1.) * (hit.strength>0)
    loss = F.binary_cross_entropy(hit.strength.clamp(1e-6,1-1e-6),
                                 (change>0).float(),reduction="none")
    return (loss*weight).sum()/weight.sum().clamp_min(1.)
