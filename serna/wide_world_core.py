"""Connect circuit observations to the regional network without a rule oracle."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .circuit_sleep import trial
from .core_consolidation import ALLOWED_REGIONS
from .custom import Action, Event
from .language import _precision
from .subconscious import features
from .verification_cases import practice
from .wide_plasticity import propose_wide


@dataclass(frozen=True)
class Encoding:
    cues: torch.Tensor
    activity: torch.Tensor


class CircuitEncoder:
    """One embedded event per visible sensor configuration, never a transition.

    The old writer is trained in the public sensor and pair-product basis.
    Learn a label-free linear readout of that basis once at cycle zero. There
    is no skip connection from the sensors to a writer input or query.
    """
    @classmethod
    def from_calibration(cls, system, inputs, readout, *, bits, batch, fidelity):
        """Reuse the original sensory coordinates after regional weights change."""
        width = system.model.config.width
        if (inputs.shape != (1 << bits, 1, width)
                or readout.shape != (width, 1 + bits*(bits+1)//2)
                or type(batch) is not int or batch < 1):
            raise ValueError("Invalid base sensor calibration")
        enc = cls.__new__(cls)
        enc.system, enc.inputs, enc.readout = system, inputs, readout
        enc.batch, enc.bits, enc.fidelity = batch, bits, fidelity
        enc.capture_reflection = True
        enc.base = enc.refresh()
        return enc

    @torch.no_grad()
    def __init__(self, system, *, bits=12, batch=256):
        self.system = system
        self.batch = batch
        model = system.model
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Need the frozen verified model")
        self.bits = bits
        table = model.tokens.weight
        states = torch.arange(1 << bits, device=table.device)
        digits = (states[:, None] >> torch.arange(bits, device=table.device)) & 1
        public = features(2*digits.float()-1)
        width = table.size(1)
        if public.size(1) > width:
            raise ValueError("More sensor features than embedding channels")
        random = torch.Generator(device="cpu").manual_seed(264819)
        projection = torch.linalg.qr(torch.randn(width, public.size(1), generator=random,
                                                dtype=torch.float64), mode="reduced").Q
        amp = table[:system.vocabulary].float().norm(dim=1).mean() / public.size(1)**.5
        signal = public @ projection.T.to(public) * amp
        bias = model.event_type.weight[Event.OUTCOME]
        self.inputs = (signal.to(table) + bias)[..., None, :].contiguous()
        hidden, activity = self.encode()
        # Fit to the alphabet of input states only, before making any worlds.
        # The readout is frozen across every intervention, arm and seed.
        gram = hidden.T @ hidden
        gram.diagonal().add_(.001 * gram.diagonal().mean())
        self.readout = torch.linalg.solve(gram, hidden.T @ public).contiguous()
        self.base = Encoding(hidden @ self.readout, activity)
        if not torch.isfinite(self.base.cues).all():
            raise FloatingPointError("Invalid initial world encoding")
        self.fidelity = dict(rmse=float((public-self.base.cues).square().mean().sqrt()),
                             sign_accuracy=float(public.eq(self.base.cues.sign()).float().mean()))

    @torch.no_grad()
    def encode(self):
        system = self.system
        model = system.model
        hidden, activity, reflection = [], [], []
        def capture(_, args):
            activity.append(system.bridge.features(args[0])[:, 0].float())
        hook = model.blocks[system.layer].output.register_forward_pre_hook(capture)
        try:
            for batch in self.inputs.split(self.batch):
                event = torch.full(batch.shape[:1], Event.OUTCOME, device=batch.device)
                with _precision(batch.device):
                    step = model.observe_inputs(batch, event, model.initial_state(len(batch)),
                                                update_memory=False, handoff="direct")
                    # Same pre-projection activations as the native REFLECT
                    # forecast. Cache only input features, never answers.
                    if getattr(self,"capture_reflection",False):
                        action = model.action_embedding.weight[Action.REFLECT].expand(len(batch),-1)
                        signal = torch.cat((step.hidden[:,0],action),-1)
                        reflection.append(model.predictor[1](model.predictor[0](signal)).float())
                hidden.append(step.hidden[:, 0].float())
        finally:
            hook.remove()
        self.reflection = torch.cat(reflection) if reflection else None
        return torch.cat(hidden), torch.cat(activity)

    @torch.no_grad()
    def refresh(self):
        hidden, activity = self.encode()
        updated = Encoding(hidden @ self.readout, activity)
        if not torch.isfinite(updated.cues).all() or not torch.isfinite(activity).all():
            raise FloatingPointError("Nonfinite circuit encoding")
        return updated

    @torch.no_grad()
    def propose(self, writer, current, gradient, *, paths):
        """Convert delayed practice errors to the existing regional writer's codes.

        The sleep loss supplies a direction in feature space. The neural writer
        produces the proposed slow matrices and the existing GLU selector
        translates them to bounded neuron-path edits. No test gradients.
        """
        magnitude = gradient.norm(dim=1)
        if not magnitude.isfinite().all() or not magnitude.count_nonzero():
            raise ValueError("No finite practice credit")
        # Select the 16 strongest practice signals before any test outcome.
        active = magnitude.topk(min(16, int(magnitude.count_nonzero()))).indices
        residual = -gradient[active] @ self.readout.T
        correction = self.system.bridge.decode(residual[:, None])[:, 0]
        def code(x):
            return (F.normalize(x, dim=-1) * (2*x.size(-1)**.5)).tanh()
        cues, outcomes = code(current.activity[active]), code(correction)
        state = self.system.empty(1)
        for i, (a, b) in enumerate(zip(cues, outcomes, strict=True), 1):
            state, decision = writer.observe(state, a, b)
            if i % 4 == 0 or i == len(active):
                state = writer.consolidate(state, decision)
        return propose_wide(self.system, state, ALLOWED_REGIONS, per_layer=paths)


def sleep_step(net, opt, table, key, kind, *, batch=16, bits=12):
    """Only the small writer and a temporary feature leaf receive derivatives."""
    values = table.detach().requires_grad_(True)
    def encode(x):
        # practice() supplies [constant, sensors, pair products]. Only visible
        # sensor values index the current regional encoding.
        sensors = (x[..., 1:1+bits] > 0).long()
        return values[(sensors << torch.arange(bits, device=x.device)).sum(-1)]
    blocks = [(encode(a), b, encode(q), y)
              for a, b, q, y in practice(key, batch, bits, values.device, kind)]
    opt.zero_grad(set_to_none=True)
    loss, rewards, _, _ = trial(net, blocks, "delayed")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
    if not values.grad.isfinite().all():
        raise FloatingPointError("Bad practice gradient")
    opt.step()
    return values.grad.detach(), float(loss.detach()), int((rewards > 0).sum())
