"""Independent local plasticity model for the regional Serena base.

The controller can select nonnegative rates, time constants and competition.
It has no projection to a weight vector. Synapses and Decision are storage
and interface types, shared so that the same reader can test different rules.
"""
from dataclasses import replace

import torch
from torch import nn

from .subconscious import Decision, Synapses


class PlasticityController(nn.Module):
    """Modulate an output using its history and four soft functional groups."""

    def __init__(self, width, context):
        super().__init__()
        # The first coordinate stores a moving activity threshold explicitly.
        h = context - 1
        self.recurrence = nn.GRUCell(10, h)
        self.membership = nn.Linear(h, 4)
        self.mix = nn.Sequential(nn.Linear(2*h+10, width), nn.SiLU(), nn.Linear(width, 12))
        self.credit = nn.Linear(context, 1)
        with torch.no_grad():
            self.mix[-1].bias.zero_()
            self.mix[-1].weight.mul_(.1)
            self.credit.bias.zero_()

    def forward(self, state, observations):
        history = self.recurrence(observations.flatten(0,1),
                                  state.strategy[...,1:].flatten(0,1)).reshape_as(state.strategy[...,1:])
        membership = self.membership(history).softmax(-1)
        means = (membership.mT @ history) / membership.sum(1).unsqueeze(-1).clamp_min(1.e-6)
        group = membership @ means
        return history, self.mix(torch.cat((observations, history, group), -1))


class HybridWriter(nn.Module):
    """Local, rate-based equations with learned modulation or fixed rates."""

    MODES = ("hybrid", "fixed")
    architecture = "serena-hybrid-2"
    prediction_scale = 1.0
    observed_targets_only = True

    def __init__(self, width=80, context=16, *, mode="hybrid"):
        super().__init__()
        if context < 2:
            raise ValueError("Need both an activity threshold and recurrent state")
        self.context = context
        self.mode = mode
        self.controller = PlasticityController(width, context)

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        if value not in self.MODES:
            raise ValueError(f"Unknown plasticity mode {value!r}")
        self._mode = value

    def empty(self, batch, outputs, inputs, device=None):
        parameter = next(self.parameters())
        z = parameter.new_zeros(batch,outputs,inputs,device=device or parameter.device)
        return Synapses(z,z.clone(),z.clone(),z.clone(),z.clone(),
                        z.new_zeros(batch,outputs,self.context),z.new_zeros(batch,1,1))

    @staticmethod
    def drives(pre, post, predicted, threshold):
        """Signed Hebbian, competing, predictive and sliding-threshold drives.

        pre [batch,1,inputs], remaining tensors [batch,outputs,1].
        Each signed channel represents the difference of opposing activities.
        The observed response supplies the teaching activity for this event.
        """
        mismatch = post-predicted
        hebb = pre*post
        anti = -pre*predicted*(.5*mismatch.abs())
        correction = pre*(.5*mismatch)
        bcm = hebb*(post.abs()-threshold)
        return hebb, anti, correction, bcm

    @staticmethod
    def _bounded(old, change):
        # Preserve recalled, untouched coordinates even outside the local range.
        return torch.where(change == 0, old, (old + change).clamp(-5., 5.))

    def forward(self, state, cue, outcome):
        if (cue.ndim != 2 or outcome.ndim != 2 or len(cue) != len(outcome)
                or state.fast.shape != (len(cue),outcome.size(1),cue.size(1))):
            raise ValueError("Expected aligned cues and observed outputs")
        w = state.fast
        x, y = cue[:,None,:], outcome.detach()[...,None].clamp(-1.,1.)
        prediction = ((w @ cue[...,None])*self.prediction_scale).tanh()
        theta = state.strategy[...,:1].clamp(0.,1.)
        count = state.count+1.
        evidence = state.evidence + x*y
        reliability = (evidence/count).abs().clamp_max(1.)
        if self.mode == "fixed":
            history = torch.zeros_like(state.strategy[...,1:])
            controls = w.new_zeros(*w.shape[:2],12)
        else:
            signals = torch.cat((prediction, y, (y-prediction).abs(), theta,
                                 reliability.mean(-1,keepdim=True), reliability.amax(-1,keepdim=True),
                                 state.trace.abs().mean(-1,keepdim=True),
                                 state.protection.mean(-1,keepdim=True),
                                 w.square().mean(-1,keepdim=True),count.reciprocal().expand_as(y)), -1)
            history, controls = self.controller(state, signals)

        mix = controls[...,:4].softmax(-1).split(1,-1)
        rate, retention, adaptation, competition, stability, capture, scaling = (
            controls[...,4:11].sigmoid().split(1,-1))
        # Competition redistributes a finite local learning budget across
        # afferents. Consistently coactive inputs accumulate more of it.
        share = ((4.+10.*competition)*reliability.square()).softmax(-1)
        susceptibility = (1.-state.protection)*share
        strength = rate*susceptibility
        branches = self.drives(x,y,prediction,theta)
        drive = sum(a*b for a,b in zip(mix,branches,strict=True))

        # Oja-like dependence on the existing weight and activity. A slower
        # multiplicative correction counteracts persistently high activity.
        damping = mix[0]*y.square()*w
        balance = .05*scaling*(.25-theta)*w
        fast = self._bounded(w,strength*(drive-damping)+susceptibility*balance)

        # Local eligibility and excitability have independent time scales.
        fade = .50+.48*retention
        trace = fade*state.trace+(1.-fade)*(x*y)
        threshold = theta+(.02+.20*adaptation)*(prediction.square()-theta)
        strategy = torch.cat((threshold,history),-1)
        # Stable co-activation protects a connection, contradictory evidence
        # releases it. Tags persist until they decay or a session is reset.
        protection = .9*state.protection+.1*stability*reliability.square()
        priority = capture*reliability
        result = Synapses(fast,state.slow,protection,trace,evidence,strategy,count)
        return result, Decision(controls[...,11].tanh(),strength,protection,priority)

    @torch.no_grad()
    def observe(self, state, cue, outcome):
        return self(state,cue,outcome)

    def feedback(self, state, signed_error, *, trace=None):
        """Three-factor update. Delayed feedback uses a pre-outcome trace."""
        tag = state.trace if trace is None else trace
        w = state.fast
        credit = torch.as_tensor(signed_error,device=w.device,dtype=w.dtype).detach()
        if (credit.shape not in (w.shape[:2],(len(w),1)) or tag.shape != w.shape
                or tag.device != w.device):
            raise ValueError("Expected one saved trace per synapse and aligned feedback")
        gain = .5 if self.mode=="fixed" else self.controller.credit(state.strategy).sigmoid()
        norm = tag.square().sum(-1,keepdim=True).clamp_min(1.)
        delta = gain*credit.clamp(-1.,1.)[...,None]*tag/norm
        return replace(state,fast=self._bounded(w,delta*(1.-state.protection)))

    def consolidate(self, state, decision):
        """Tag-dependent capture with saturating first-order kinetics."""
        tagged = state.trace.abs().clamp_max(1.)*decision.priority
        fraction = -torch.expm1(-2.*tagged*(1.-state.protection))
        return replace(state,slow=state.slow+fraction*(state.fast-state.slow))
