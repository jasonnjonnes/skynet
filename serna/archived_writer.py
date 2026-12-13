"""Compatibility implementation for serena-hybrid-1 and historical controls.

The runtime keeps the original Synapses layout and a single copy of the
trained local writer. No loss, gradient, task ID or future outcome is an input.
The same forward operations can be differentiated through during sleep.
"""
from dataclasses import replace

import torch
from torch import nn

from .subconscious import Decision, Subconscious, Synapses, forecast


class CircuitControl(nn.Module):
    """Softly pool related output rows within each matrix, never across examples."""

    def __init__(self, width, context):
        super().__init__()
        self.groups = nn.Linear(context, 4)
        self.mix = nn.Sequential(nn.Linear(2 * context + 6, width), nn.SiLU(),
                                 nn.Linear(width, 10))
        self.credit = nn.Linear(context, 1)
        # Begin near the trained writer, but with nonzero local alternatives.
        # The biases are trainable and use no calibration or exam examples.
        with torch.no_grad():
            self.mix[-1].weight.mul_(.25)
            self.mix[-1].bias.zero_()
            self.mix[-1].bias[0] = 3.
            self.credit.bias.zero_()

    def forward(self, state, proposal, pred, obs):
        history = proposal.strategy
        share = self.groups(history).softmax(-1)
        pooled = (share.mT @ history) / share.sum(1).unsqueeze(-1).clamp_min(1.e-6)
        circuit = share @ pooled
        signals = torch.stack((pred, obs, (pred-obs).abs(), state.protection.mean(-1),
                               state.trace.abs().mean(-1), state.fast.abs().mean(-1)), -1)
        controls = self.mix(torch.cat((history, circuit, signals), -1))
        return controls


class ArchivedWriter(Subconscious):
    """One shared optimizer for arbitrary output and input counts.

    The hybrid arm combines learned signed updates with explicit associations,
    decorrelation, local prediction errors and recent eligibility. The neural
    arm keeps the same recurrent learner and inputs without those proposals.
    Fixed uses no learned parameters. Legacy reproduces the original writer.
    """

    MODES = ("hybrid", "neural", "fixed", "legacy")

    def __init__(self, width=32, context=16, *, mode="hybrid"):
        super().__init__(width=width, context=context)
        self.mode = mode
        self.controller = CircuitControl(width, context)

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        if value not in self.MODES:
            raise ValueError(f"Unknown writer mode {value!r}")
        self._mode = value

    @classmethod
    def from_writer(cls, writer, *, mode="hybrid"):
        """Import a local writer without aliasing or reinitializing its weights."""
        if not isinstance(writer, Subconscious):
            raise TypeError("Expected a trained Subconscious writer")
        source = next(writer.parameters())
        result = cls(writer.local.out_features, writer.context, mode=mode).to(source)
        weights = writer.state_dict()
        if not isinstance(writer, cls):
            weights.update({"controller." + key: value
                            for key, value in result.controller.state_dict().items()})
        result.load_state_dict(weights, strict=True)
        return result.train(writer.training)

    @staticmethod
    def _fixed(state, cue, obs, pred, ablate):
        # A normalized local delta rule with a decaying Hebbian trace and
        # activity-dependent damping. No model parameter enters this arm.
        w = state.fast
        signal = cue[:, None] * obs[..., None]
        count = state.count + 1.
        evidence = state.evidence + signal
        trace = torch.lerp(state.trace, signal, .35)
        history = (evidence / count).abs().clamp_max(1.)
        p = state.protection if ablate != "protect" else torch.zeros_like(w)
        protect = history * .5 if ablate != "protect" else p
        strength = .65 * (1-p) / cue.square().sum(-1).clamp_min(1.)[:, None, None]
        change = cue[:, None] * (obs-pred)[..., None] - .01 * pred.square()[..., None] * w
        fast = (w + strength * change).clamp(-5., 5.)
        result = Synapses(fast, state.slow, protect, trace, evidence, state.strategy, count)
        return result, Decision(torch.zeros_like(obs), strength, protect, history)

    def forward(self, state, cue, outcome, *, ablate=None):
        if self.mode == "legacy":
            return super().forward(state, cue, outcome, ablate=ablate)
        if (cue.ndim != 2 or outcome.ndim != 2 or len(cue) != len(outcome)
                or state.fast.shape != (len(cue), outcome.size(1), cue.size(1))):
            raise ValueError("One cue and one observed outcome per memory matrix")
        w = state.fast
        pred = (.5 * forecast(w, cue)).tanh()
        obs = outcome.detach()
        if self.mode == "fixed":
            return self._fixed(state, cue, obs, pred, ablate)

        proposal, decision = super().forward(state, cue, outcome, ablate=ablate)
        controls = self.controller(state, proposal, pred, obs)
        rate, duration, protection, commit, damping = controls[..., 5:].tanh().unbind(-1)
        # The strategy GRU changes future susceptibility to learning. Adjust
        # the local gates in [0,1] without saturating already protected cells.
        def adjust(gate, modulation):
            return gate + gate * (1-gate) * modulation[..., None]

        p = state.protection if ablate != "protect" else torch.zeros_like(w)
        guard = adjust(proposal.protection, protection)
        priority = adjust(decision.priority, commit)
        # Blend old and new time constants. The learned local trace already
        # includes the observed signal and a synapse-specific retention rate.
        signal = cue[:, None] * obs[..., None]
        trace = .8 * proposal.trace + .2 * torch.lerp(
            state.trace, signal, (.5 - .5 * duration)[..., None])
        scale = (1 + .5 * rate)[..., None]
        learned = (proposal.fast-w) * scale
        strength = decision.strength * scale
        if self.mode == "hybrid":
            neural, hebb, anti, error, recent = controls[..., :5].softmax(-1).unbind(-1)
            # Anti-Hebbian weakening applies to a competing response. Earlier
            # eligibility is useful when the new observation supports it.
            mismatch = obs-pred
            competition = -pred * mismatch.abs()
            correction = cue[:, None] * mismatch[..., None]
            association = hebb[..., None] * signal
            decorrelate = (anti * competition)[..., None] * cue[:, None]
            agreement = (obs * pred).tanh()
            delayed = (recent * agreement)[..., None] * state.trace
            local = association + decorrelate + error[..., None] * correction + delayed
            # Bound total input energy across both speech and sensor bases.
            energy = cue.square().sum(-1).clamp_min(1.)[:, None, None]
            sensitivity = scale * (1-p) / energy
            shrink = .01 * (1+damping)[..., None] * pred.square()[..., None] * w
            delta = neural[..., None] * learned + sensitivity * (local-shrink)
            strength = neural[..., None] * strength + (1-neural[..., None]) * sensitivity
        else:
            delta = learned
        fast = (w + delta).clamp(-5., 5.)
        result = replace(proposal, fast=fast, trace=trace, protection=guard)
        return result, Decision(decision.expected_gain, strength.clamp_max(1.), guard, priority)

    def consolidate(self, state, decision, *, ablate=None):
        if self.mode != "fixed":
            # Learned retain and promote gates also see the circuit priorities.
            return super().consolidate(state, decision, ablate=ablate)
        rate = .25 * decision.priority * (1-state.protection)
        if ablate == "commit":
            rate = torch.full_like(rate, .5)
        return replace(state, slow=torch.lerp(state.slow, state.fast, rate))

    def feedback(self, state, signed_error, *, trace=None):
        """Assign signed credit to the eligible synapses of a prior forecast.

        Pass a saved [batch, outputs, inputs] trace for a delayed outcome.
        Errors are per output, or shared within a matrix. Even a shared signal
        leaves cells with zero eligibility untouched. Promotion is separate.
        """
        w = state.fast
        eligibility = state.trace if trace is None else trace
        signed = torch.as_tensor(signed_error, device=w.device, dtype=w.dtype).detach()
        if (signed.shape not in (w.shape[:2], (len(w), 1)) or eligibility.shape != w.shape
                or eligibility.device != w.device):
            raise ValueError("Expected aligned eligibility and signed feedback")
        if self.mode == "legacy":
            return state
        rate = .05 if self.mode == "fixed" else .1 * self.controller.credit(state.strategy).sigmoid()
        change = rate * signed.clamp(-1, 1)[..., None] * eligibility.clamp(-1, 1)
        delta = change * (1-state.protection)
        # A recalled or externally supplied matrix can exceed the local write
        # bound. Delayed credit must never clamp its unrelated entries.
        fast = torch.where((delta == 0) & (w.abs() > 5.), w, (w + delta).clamp(-5., 5.))
        return replace(state, fast=fast)
