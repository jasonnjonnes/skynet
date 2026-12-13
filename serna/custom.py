"""Serena's from-scratch recurrent model with sparse skills and online plasticity."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
import math

from safetensors.torch import load, save
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import grouped
from .reasoning import ReasoningLoop, ReasoningTrace, apply_reasoning_hook, reasoning_loss


ARCHIVED_HYBRID = "serena-hybrid-1"
HYBRID = "serena-hybrid-2"
METAPLASTIC = "serena-metaplastic-1"


def writer_type(architecture):
    """Checkpoint architecture is independent of the active comparison mode."""
    if architecture is None:
        from .subconscious import Subconscious
        return Subconscious
    if architecture == ARCHIVED_HYBRID:
        from .archived_writer import ArchivedWriter
        return ArchivedWriter
    if architecture == HYBRID:
        from .hybrid_writer import HybridWriter
        return HybridWriter
    if architecture == METAPLASTIC:
        from .metaplastic import MetaWriter
        return MetaWriter
    raise ValueError("Unsupported native writer checkpoint")


def writer_kind(writer):
    # Both migration paths include a subclass with the same runtime mode.
    # Match exact types so the checkpoint always requests the right tensors.
    for kind in (None, HYBRID, ARCHIVED_HYBRID, METAPLASTIC):
        if type(writer) is writer_type(kind):
            return kind
    raise ValueError("Expected a complete regional model with a native writer and verifier.")


class Event(IntEnum):
    MESSAGE = 0
    TICK = 1
    OUTCOME = 2
    SPEECH = 3


class Action(IntEnum):
    WAIT = 0
    REFLECT = 1
    SPEAK = 2
    ASK = 3
    DEFER = 4
    INVESTIGATE = 5


@dataclass(frozen=True)
class SerenaConfig:
    vocab_size: int = 32768
    width: int = 1536
    layers: int = 16
    skill_width: int = 4352
    skills: int = 8
    skill_rank: int = 16
    subconscious_width: int = 768
    memory_width: int = 128
    latent_width: int = 256

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in vars(self).values()):
            raise ValueError("All custom model dimensions must be positive integers.")
        if self.skills < 2 or self.latent_width < 2:
            raise ValueError("The custom model needs at least two skills and two latent features.")

    @classmethod
    def tiny(cls):
        return cls(vocab_size=272, width=48, layers=2, skill_width=80, skills=3,
                   skill_rank=4, subconscious_width=32, memory_width=12, latent_width=16)


@dataclass
class SerenaState:
    recurrence: Tensor
    subconscious: Tensor
    fast_weights: Tensor
    expected: Tensor
    eligibility: Tensor | None = None
    plasticity: Tensor | None = None

    def repeat_pairs(self):
        return type(self)(**{k: v.repeat_interleave(2, dim=int(k == "recurrence"))
                             for k, v in vars(self).items() if v is not None})

    def snapshot(self) -> bytes:
        return save({name: value.detach().to(device="cpu").contiguous()
                     for name, value in vars(self).items() if value is not None})


@dataclass(kw_only=True)
class GroupState(SerenaState):
    """Transient inter-group credit and links, one pair of matrices per stream."""
    pathways: Tensor
    path_trace: Tensor


@dataclass
class Step:
    state: SerenaState
    action: Tensor
    action_logits: Tensor
    skill: Tensor
    hidden: Tensor
    next_latents: Tensor
    observed_latent: Tensor
    monitor_logits: Tensor
    routing_loss: Tensor
    write_strength: Tensor
    memory_address: Tensor
    editor_context: Tensor
    activity: Tensor | None = None
    reasoning: ReasoningTrace | None = None
    group_drive: Tensor | None = None
    group_valid: Tensor | None = None

    def group_signals(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return firing in each exchange and the directed second-exchange drive.

        Each tensor is [batch, tokens, regions, groups]. Only the layer
        dimension is averaged. Preserve gradients to the original forward
        pass and exclude padding, silenced recipients and disabled messages.
        """
        if self.activity is None:
            raise ValueError("Group signals require a regional Serena step")
        first, second = self.activity.float().mean(dim=2).unbind(dim=2)
        received = self.group_drive if self.group_drive is not None else torch.zeros_like(first)
        if self.group_valid is not None:
            pad = ~self.group_valid[..., None, None]
            first, second, received = (v.masked_fill(pad, 0.) for v in (first, second, received))
        return first, second, received


def is_writer_parameter(name: str) -> bool:
    return name.startswith(("memory_key.", "memory_value.", "memory_to_core.", "write_gate.",
                            "core_to_subconscious.", "consolidate."))


class Skill(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input = nn.Linear(config.width, 2 * config.skill_width, bias=False)
        self.output = nn.Linear(config.skill_width, config.width, bias=False)
        self.lora_down = nn.Linear(config.width, config.skill_rank, bias=False)
        self.lora_up = nn.Linear(config.skill_rank, config.width, bias=False)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, hidden):
        gate, value = self.input(hidden).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value) + self.lora_up(self.lora_down(hidden))


class RecurrentBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pre_norm = nn.LayerNorm(config.width)
        self.skill_norm = nn.LayerNorm(config.width)
        self.input = nn.Linear(config.width, 2 * config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)
        self.decay_logit = nn.Parameter(torch.empty(config.width))
        # Spread retention times over roughly 2 to 512 token steps.
        half_life = torch.logspace(math.log10(2.0), math.log10(512.0), config.width, dtype=torch.float32)
        with torch.no_grad():
            self.decay_logit.copy_(torch.logit(torch.exp(-math.log(2.0) / half_life)))
        self.skills = nn.ModuleList(Skill(config) for _ in range(config.skills))

    def forward(self, hidden, previous, assignments, strength, edit=None):
        source, gate = self.input(self.pre_norm(hidden)).chunk(2, dim=-1)
        decay = self.decay_logit.float().sigmoid()
        recurrent = recurrent_scan(source, decay, previous)
        mixed = recurrent.to(hidden.dtype) * gate.sigmoid()
        hidden = hidden + self.output(mixed)
        if edit is not None:
            adapter, scale = edit
            hidden = hidden + (adapter(mixed) * scale[:, None, None]).to(hidden.dtype)
        input_to_skill = self.skill_norm(hidden)
        # Each row runs exactly one expert. Group rows once per event in the core.
        update = torch.zeros_like(hidden)
        for skill, indices in assignments:
            selected = input_to_skill.index_select(0, indices)
            values = self.skills[skill](selected) * strength.index_select(0, indices)
            update = update.index_copy(0, indices, values)
        return hidden + update, recurrent[:, -1]


def recurrent_scan(source: Tensor, decay: Tensor, previous: Tensor, *, fused=False) -> Tensor:
    """Evaluate the causal affine recurrence with an FP32 carry."""
    if (fused and source.is_cuda and source.stride(2) == 1 and source.size(-1) % 64 == 0
            and source.dtype in (torch.bfloat16, torch.float32) and decay.dtype == torch.float32
            and previous.dtype == torch.float32 and previous.is_contiguous() and decay.is_contiguous()
            and decay.device == previous.device == source.device and decay.shape == source.shape[2:]
            and previous.shape == (source.size(0), source.size(2)) and source.size(0) > 0
            and source.size(1) <= 512 and source.size(1) > 0):
        from .regional_cuda import ChannelScan
        return ChannelScan.apply(source, decay, previous)
    values = source.float() * (1 - decay)
    offset = 1
    while offset < source.shape[1]:
        following = values[:, offset:] + values[:, :-offset] * decay.pow(offset)
        values = torch.cat((values[:, :offset], following), dim=1)
        offset *= 2
    positions = torch.arange(1, source.shape[1] + 1, device=source.device).unsqueeze(1)
    return values + previous.unsqueeze(1) * decay.pow(positions)


class SubconsciousCell(nn.GRUCell):
    def forward(self, inputs, previous):
        if not inputs.is_cuda or inputs.dtype != torch.bfloat16:
            return super().forward(inputs, previous)

        # PyTorch 2.2 lacks a fused BF16 CUDA GRUCell kernel.
        input_reset, input_update, input_value = F.linear(inputs, self.weight_ih, self.bias_ih).float().chunk(3, dim=-1)
        state_reset, state_update, state_value = F.linear(previous, self.weight_hh, self.bias_hh).float().chunk(3, dim=-1)
        reset = (input_reset + state_reset).sigmoid()
        update = (input_update + state_update).sigmoid()
        candidate = (input_value + reset * state_value).tanh()
        return torch.lerp(candidate, previous.float(), update).to(inputs.dtype)


class _SerenaCore(nn.Module):
    """One recurring event step. Action selection and decoding are independent outputs."""

    def __init__(self, config: SerenaConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.event_type = nn.Embedding(len(Event), config.width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.event_type.weight, std=0.02)
        self.final_norm = nn.LayerNorm(config.width)

        self.observe_projection = nn.Linear(config.width, config.subconscious_width)
        self.reconsider = SubconsciousCell(config.subconscious_width, config.subconscious_width)
        self.memory_key = nn.Linear(config.subconscious_width, config.memory_width)
        self.memory_to_core = nn.Linear(config.memory_width, config.width, bias=False)
        self.core_to_subconscious = nn.Linear(config.width + config.latent_width, config.subconscious_width)
        self.consolidate = SubconsciousCell(config.subconscious_width, config.subconscious_width)
        self.memory_value = nn.Linear(config.subconscious_width, config.memory_width)
        self.write_gate = nn.Linear(config.subconscious_width, 1)
        nn.init.constant_(self.write_gate.bias, -3.0)

        self.observation_latent = nn.Linear(config.width, config.latent_width)
        self.action_embedding = nn.Embedding(len(Action), config.latent_width)
        self.predictor = nn.Sequential(nn.Linear(config.width + config.latent_width, config.subconscious_width),
                                       nn.SiLU(), nn.Linear(config.subconscious_width, config.latent_width))
        self.monitor = nn.Sequential(nn.Linear(config.latent_width + config.subconscious_width, config.latent_width),
                                     nn.SiLU(), nn.Linear(config.latent_width, 1))
        self.action_policy = nn.Linear(config.width + config.subconscious_width, len(Action))

    def initial_state(self, batch_size: int) -> SerenaState:
        c = self.config
        new = self.tokens.weight.new_zeros
        return SerenaState(
            new((c.layers, batch_size, c.width), dtype=torch.float32),
            new((batch_size, c.subconscious_width)),
            new((batch_size, c.skills, c.memory_width, c.memory_width), dtype=torch.float32),
            new((batch_size, c.latent_width), dtype=torch.float32),
        )

    def restore(self, snapshot: bytes) -> SerenaState:
        tensors = load(snapshot)
        if "expected" not in tensors or tensors["expected"].ndim != 2:
            raise ValueError("Invalid custom Serena state snapshot.")
        expected = self.initial_state(tensors["expected"].shape[0])
        if set(tensors) != {k for k, v in vars(expected).items() if v is not None}:
            raise ValueError("State snapshot does not match this architecture.")
        for name, value in tensors.items():
            target = getattr(expected, name)
            if value.shape != target.shape or not torch.isfinite(value).all().item():
                raise ValueError(f"Invalid {name} in the custom Serena state.")
            tensors[name] = value.to(device=target.device, dtype=target.dtype)
        return type(expected)(**tensors)

    def propose_memory(self, memory, skill, key, subconscious, event, *, explore=False):
        rows = torch.arange(skill.shape[0], device=skill.device)
        logit = self.write_gate(subconscious).float()
        strength = torch.ones_like(logit) if explore else logit.sigmoid()
        strength = 0.15 * strength * (event != Event.TICK).unsqueeze(-1)
        value = self.memory_value(subconscious).float().tanh()
        delta = strength.unsqueeze(-1) * value.unsqueeze(-1) * key.unsqueeze(1)
        slot = memory[rows, skill]
        proposed = memory.index_put((rows, skill), (0.999 * slot + delta).clamp(-1, 1))
        return proposed, strength.squeeze(-1), logit.squeeze(-1)

    def sensory_input(self, token_ids, event):
        return self.tokens(token_ids) + self.event_type(event).unsqueeze(1)

    def observe(self, token_ids: Tensor, event: Tensor, state: SerenaState, *,
                update_memory: bool = True, action_override: Tensor | None = None,
                core_edits: dict[int, tuple[nn.Module, Tensor]] | None = None, **options) -> Step:
        if token_ids.ndim != 2 or token_ids.shape[1] < 1 or event.shape != token_ids.shape[:1]:
            raise ValueError("Expected token IDs [batch, length] and event IDs [batch].")
        inputs = self.sensory_input(token_ids, event)
        return self.observe_inputs(inputs, event, state, update_memory=update_memory,
                                   action_override=action_override, core_edits=core_edits, **options)

    def observe_inputs(self, inputs: Tensor, event: Tensor, state: SerenaState, *,
                       update_memory: bool = True, action_override: Tensor | None = None,
                       core_edits: dict[int, tuple[nn.Module, Tensor]] | None = None, **options) -> Step:
        """Observe an embedded event including its event-type bias."""
        if (inputs.ndim != 3 or inputs.size(1) < 1 or inputs.size(-1) != self.config.width
                or not inputs.is_floating_point() or event.shape != inputs.shape[:1]):
            raise ValueError("Expected embedded events [batch, length, width] and event IDs [batch]")
        batch = len(inputs)
        drives = []
        if isinstance(self, CustomSerena):
            options["words"] = inputs - self.event_type(event)[:, None]
            options["speech"] = (event == Event.SPEECH)[:, None]
            if self.group_paths:
                options["group_drives"] = drives
        hidden, recurrent, subconscious, active_skill, key, routing_loss, activity, reasoning, memory_address = self.process(
            inputs, state, core_edits, **options)
        editor_context = subconscious
        rows = torch.arange(batch, device=inputs.device)
        mask = options.get("valid")
        if mask is None:
            current = hidden[:, -1]
            pooled = inputs.mean(dim=1)
        else:
            lengths = mask.sum(1).clamp_min(1)
            current = hidden[rows, lengths - 1]
            pooled = (inputs * mask[..., None]).sum(1) / lengths[:, None].to(inputs.dtype)
        observed = F.normalize(self.observation_latent(pooled).float(), dim=-1)
        error = (observed - state.expected).to(current.dtype)
        evidence = self.core_to_subconscious(torch.cat((current, error), dim=-1))
        subconscious = self.consolidate(evidence, subconscious)
        if activity is not None:
            # The writer sees the completed observation, independent of the
            # causal read used for individual language predictions.
            subconscious = subconscious + 0.25 * memory_address.to(subconscious.dtype)
        memory = state.fast_weights
        strength = hidden.new_zeros((batch,), dtype=torch.float32)
        if update_memory:
            memory, strength, _ = self.propose_memory(memory, active_skill, key, subconscious, event)

        actions = self.action_embedding.weight.unsqueeze(0).expand(batch, -1, -1)
        expanded = current.unsqueeze(1).expand(-1, len(Action), -1)
        future = self.predictor(torch.cat((expanded, actions), dim=-1))
        monitored = subconscious.unsqueeze(1).expand(-1, len(Action), -1)
        monitor = self.monitor(torch.cat((future, monitored), dim=-1)).squeeze(-1)
        action_logits = self.action_policy(torch.cat((current, subconscious), dim=-1)) + monitor.tanh()
        choice = action_logits.argmax(dim=-1) if action_override is None else action_override
        predicted = F.normalize(future.float(), dim=-1)
        updated = replace(state, recurrence=torch.stack(recurrent), subconscious=subconscious,
                          fast_weights=memory, expected=predicted[rows, choice])
        if activity is not None:
            updated = self.trace(updated, activity, mask)
        return Step(
            state=updated, activity=activity, reasoning=reasoning,
            group_drive=torch.stack(drives).mean(0) if drives else None,
            group_valid=mask,
            action=choice, action_logits=action_logits, skill=active_skill, hidden=hidden,
            next_latents=predicted, observed_latent=observed, monitor_logits=monitor,
            routing_loss=routing_loss, write_strength=strength, memory_address=memory_address, editor_context=editor_context,
        )

    def speech_logits(self, hidden: Tensor, vocab_size: int | None = None) -> Tensor:
        """Tied token readout for speech or causal language training."""
        return F.linear(hidden, self.tokens.weight[:vocab_size])

    def training_losses(self, step: Step, following: Step, *, chosen_action: Tensor,
                        verified_progress: Tensor, next_tokens: Tensor) -> dict[str, Tensor]:
        """Combine transition, language, action, and independent outcome supervision."""
        rows = torch.arange(chosen_action.shape[0], device=chosen_action.device)
        predictor = step.next_latents[rows, chosen_action]
        jepa = (1 - F.cosine_similarity(predictor, following.observed_latent.detach(), dim=-1)).mean()
        # Maintain variation in the learned target representation across observations.
        variation = following.observed_latent.float().std(dim=0, unbiased=False)
        minimum_variation = 0.5 / math.sqrt(self.config.latent_width)
        variance = F.relu(minimum_variation - variation).mean()
        monitor = F.binary_cross_entropy_with_logits(step.monitor_logits[rows, chosen_action].float(),
                                                    verified_progress.float())
        language = F.cross_entropy(self.speech_logits(step.hidden).float().flatten(0, 1), next_tokens.flatten())
        return {
            "language": language,
            "reasoning": reasoning_loss(step.reasoning, self.speech_logits, next_tokens),
            "action": F.cross_entropy(step.action_logits.float(), chosen_action),
            "jepa": jepa + variance,
            "monitor": monitor,
            "routing": step.routing_loss,
        }


class LegacySerena(_SerenaCore):
    """Load existing one-skill checkpoints without changing their computation."""

    def __init__(self, config):
        super().__init__(config)
        self.blocks = nn.ModuleList(RecurrentBlock(config) for _ in range(config.layers))
        self.skill_router = nn.Linear(config.subconscious_width, config.skills)

    def process(self, inputs, state, core_edits):
        # Routing sees the prior state and the first token. Hidden states remain causal.
        subconscious = self.reconsider(self.observe_projection(inputs[:, 0]), state.subconscious)
        probabilities = self.skill_router(subconscious).float().softmax(dim=-1)
        active_skill = probabilities.argmax(dim=-1)
        selected = probabilities.gather(1, active_skill.unsqueeze(1))
        routed = (1 + (selected - selected.detach())).to(inputs.dtype).unsqueeze(-1)
        assignments = [(skill, torch.where(active_skill == skill)[0]) for skill in active_skill.unique().tolist()]
        load_fraction = F.one_hot(active_skill, self.config.skills).float().mean(dim=0)
        routing_loss = self.config.skills * (load_fraction * probabilities.mean(dim=0)).sum()

        rows = torch.arange(inputs.size(0), device=inputs.device)
        slot = state.fast_weights[rows, active_skill]
        key = F.normalize(self.memory_key(subconscious).float(), dim=-1)
        recalled = torch.bmm(slot, key.unsqueeze(-1)).squeeze(-1)
        hidden = inputs + self.memory_to_core(recalled.to(inputs.dtype)).unsqueeze(1)
        recurrent = []
        for index, (block, previous) in enumerate(zip(self.blocks, state.recurrence)):
            edit = core_edits.get(index) if core_edits is not None else None
            hidden, next_state = block(hidden, previous, assignments, routed, edit)
            recurrent.append(next_state)
        hidden = self.final_norm(hidden)

        return hidden, recurrent, subconscious, active_skill, key, routing_loss, None, None, subconscious


REGIONS = ("language", "memory", "reasoning", "prediction", "subconscious", "monitor")
N = len(REGIONS)
# Calibrated on split speech windows. Applies only to direct token conditioning.
SPEECH_FEEDBACK_GAIN = 1.0 / 16


class RegionalBlock(nn.Module):
    """Local excitation, competitive inhibition and two synchronous exchanges."""

    def __init__(self, config):
        super().__init__()
        d, g, k = config.width // N, config.skills, config.skill_rank
        self.pre_norm = nn.LayerNorm(config.width)
        self.input = nn.Linear(config.width, 2 * config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)
        half_life = torch.logspace(math.log10(2), math.log10(512), config.width, dtype=torch.float32)
        self.decay_logit = nn.Parameter(torch.logit(torch.exp(-math.log(2) / half_life)).to(torch.get_default_dtype()))
        self.links = nn.Parameter(torch.full((N, N), 0.15))
        self.threshold = nn.Parameter(torch.zeros(N, g))
        self.dendrites = nn.Parameter(torch.randn(N, d, g * k) / math.sqrt(d))
        self.axons = nn.Parameter(torch.randn(N, g * k, d) / math.sqrt(g * k))
        self.skills = nn.ModuleList(nn.Sequential(
            nn.Linear(d, 2 * config.skill_width, bias=False), nn.GLU(), nn.Linear(config.skill_width, d, bias=False)
        ) for _ in range(N * g))

        self.batched = False
        self.fused_scan = False
        self.plastic_indices = ()
        self.credit = None

    def _record_credit(self, activity):
        def hook(gradient):
            # Local first-order sensitivity of the measured objective.
            with torch.no_grad():
                self.credit.add_((gradient * activity).abs().sum((0, 1)))
        return hook

    def recruit(self, x, silenced, replay, drive=None):
        # A group's own low-rank features both excite it and carry its signal.
        # No domain labels, expert logits, assigned winners or minimum active count.
        b, t, _, d = x.shape
        g = self.threshold.shape[1]
        local = x.reshape(b * t, N, d).transpose(0, 1)
        features = torch.bmm(local, self.dendrites).transpose(0, 1).reshape(b, t, N, g, -1)
        energy = (features.float().square().mean(-1) + 1e-6).sqrt()
        inhibition = 0.65 * energy.mean(-1, keepdim=True) + 0.35 * energy.mean((-1, -2), keepdim=True)
        margin = energy - inhibition - 0.10 - 0.4 * self.threshold.float().tanh()
        if drive is not None:
            margin = margin + drive
        activity = (3 * F.relu(margin)).tanh()
        if replay is not None:
            # Experimental intervention only. A recorded pattern replaces local firing.
            activity = replay
        if silenced is not None:
            activity = activity.masked_fill(silenced, 0)
        if self.credit is not None and activity.requires_grad:
            activity.register_hook(self._record_credit(activity.detach()))
        local_signal = features * activity.to(features.dtype).unsqueeze(-1)
        signal = torch.bmm(local_signal.reshape(b * t, N, -1).transpose(0, 1), self.axons)
        signal = signal.transpose(0, 1).reshape_as(x)

        if self.batched:
            return signal + grouped.grouped_signal(self, x, activity), activity, torch.sigmoid(10 * margin)

        # Group nonzero positions once. Only these rows enter the wide matrices.
        active = activity.reshape(-1, N * g).T > 0
        groups, rows = active.nonzero(as_tuple=True)
        counts = active.sum(1).tolist()
        positions = rows * N + groups // g
        values = x.reshape(-1, d).index_select(0, positions)
        chunks = [unit(part) for unit, part in zip(self.skills, values.split(counts)) if len(part)]
        if chunks:
            # Distinct destinations and a fixed reduction order keep replay deterministic.
            indices = positions * g + groups % g
            outputs = torch.cat(chunks) * activity.reshape(-1)[indices, None].to(x.dtype)
            buffer = x.new_zeros(b * t * N * g, d).index_copy(0, indices, outputs.to(x.dtype))
            signal = signal + buffer.view(b, t, N, g, d).sum(-2)
        return signal, activity, torch.sigmoid(10 * margin)

    def forward(self, hidden, previous, plasticity, edit, silenced, communicate, replay,
                *, pathways=None, group_drives=None):
        source, gate = self.input(self.pre_norm(hidden)).chunk(2, dim=-1)
        recurrent = recurrent_scan(source, self.decay_logit.float().sigmoid(), previous,
                                   fused=self.fused_scan and self.batched and self.parallel_glu is not None)
        mixed = recurrent.to(hidden.dtype) * gate.sigmoid()
        hidden = hidden + self.output(mixed)
        if edit is not None:
            adapter, scale = edit
            hidden = hidden + (adapter(mixed) * scale[:, None, None]).to(hidden.dtype)
        regions = hidden.unflatten(-1, (N, -1))
        links = (self.links.float() + plasticity).tanh() / math.sqrt(N)
        links = links.masked_fill(torch.eye(N, device=links.device, dtype=torch.bool), 0)
        activity, occupancy = [], []
        for exchange in range(2):
            x = F.layer_norm(regions, (regions.shape[-1],))
            pattern = None if replay is None else replay[:, :, exchange]
            drive = None
            if exchange and communicate and pathways is not None:
                # The first exchange sends the same token's firing pattern
                # along directed group links. Bound the shift in recruitment
                # margin to the size of the fixed local inhibitory offset.
                sources = F.normalize(activity[0].flatten(-2), dim=-1, eps=1.)
                message = torch.bmm(sources, pathways.mT).float().reshape_as(activity[0])
                drive = .1 * (message / .25).tanh()
                # Capture the exact drive before feedback changes the links.
                # Replayed firing overrides recruitment, so it receives none.
                if group_drives is not None and pattern is None:
                    group_drives.append(drive if silenced is None else drive.masked_fill(silenced, 0.))
            signal, firing, proxy = self.recruit(x, silenced, pattern, drive)
            if communicate:
                signal = signal + torch.matmul(links[:, None].to(signal.dtype), signal)
            regions = regions + (0.25 * signal).to(regions.dtype)
            activity.append(firing)
            occupancy.append(proxy)
        return regions.flatten(-2), recurrent[:, -1], torch.stack(activity, 2), torch.stack(occupancy, 2)


class CustomSerena(_SerenaCore):
    """Serena's regional recurrent network. All regions are available at each step."""

    def __init__(self, config, *, with_reasoner=True):
        super().__init__(config)
        self.group_paths = False
        if config.width % N or config.memory_width < config.skills:
            raise ValueError("Use equal regional widths and at least one memory coordinate per slot.")
        d = config.width // N
        self.blocks = nn.ModuleList(RegionalBlock(config) for _ in range(config.layers))
        self.context_input = nn.Linear(config.subconscious_width, d, bias=False)
        self.prediction_input = nn.Linear(config.latent_width, d, bias=False)
        self.error_input = nn.Linear(config.latent_width, d, bias=False)
        self.upgraded_reasoner = not with_reasoner
        if with_reasoner:
            # Keep historical CPU minibatch draws independent of this extra module.
            with torch.random.fork_rng(devices=[]):
                self.reasoner = ReasoningLoop(config.width, REGIONS)

    def attach_reasoner(self):
        """Give pre-loop checkpoints a trainable exit while preserving their predictions."""
        if hasattr(self, "reasoner"):
            raise ValueError("This regional model already has a reasoning loop")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            loop = ReasoningLoop(self.config.width, REGIONS)
        nn.init.zeros_(loop.continue_head.weight)
        nn.init.constant_(loop.continue_head.bias, -1.0)
        self.reasoner = loop.to(self.tokens.weight).train(self.training)

    def attach_verifier(self, *, hybrid=False, writer_architecture=None):
        """Opt in to the independent edit verifier and writer.

        Fresh modules are untrained. They have no effect on observe() until
        the caller explicitly supplies edits after evaluating a proposal.
        """
        from .verification import EditVerifier

        if hybrid:
            if writer_architecture not in (None, HYBRID):
                raise ValueError("Conflicting native writer architectures")
            writer_architecture = HYBRID
        if hasattr(self, "native_writer") or hasattr(self, "verifier"):
            current = writer_kind(getattr(self, "native_writer", None))
            if (not isinstance(getattr(self, "verifier", None), EditVerifier)
                    or (writer_architecture is not None and current != writer_architecture)):
                raise ValueError("Incomplete or incompatible verifier modules")
            return self
        device = self.tokens.weight.device
        # Construct on CPU without shifting subsequent minibatch draws. During
        # checkpoint loading the strict state dict supplies every meta tensor.
        with torch.random.fork_rng(devices=[]), torch.device("meta" if device.type == "meta" else "cpu"):
            writer = writer_type(writer_architecture)()
            verifier = EditVerifier()
        self.native_writer = writer.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self.verifier = verifier.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        return self

    def world_learner(self, vocabulary, *, writer=None, encoder=None, bits=12):
        """Start the integrated world learner without mutating checkpoint modules."""
        from copy import deepcopy
        from .wide_world_core import CircuitEncoder
        from .world_learner import WorldLearner
        if encoder is None:
            encoder = CircuitEncoder(self.verified_learner(vocabulary), bits=bits)
        if encoder.system.model is not self or encoder.bits != bits:
            raise ValueError("Sensor encoder belongs to a different model or alphabet")
        local = deepcopy(self.native_writer if writer is None else writer)
        return WorldLearner(encoder, local).to(self.tokens.weight.device).train().requires_grad_(True)

    def verified_learner(self, vocabulary, *, layer=-1):
        """Build a session with the writer and protected judge in this checkpoint."""
        from .subconscious_regional import RegionalLearner
        if not hasattr(self, "verifier") or not bool(self.verifier.ready):
            raise ValueError("Load a trained verified checkpoint first")
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise ValueError("Freeze the model and use evaluation mode before online updates")
        width = self.config.width // len(REGIONS)
        return RegionalLearner(self, self.native_writer, vocabulary=vocabulary, layer=layer,
                               inputs=min(12, width), outputs=min(8, width))

    def initial_state(self, batch_size):
        state = super().initial_state(batch_size)
        links = state.expected.new_zeros(batch_size, N, N)
        state = replace(state, eligibility=links, plasticity=links.clone())
        if self.group_paths:
            width = N * self.config.skills
            control = getattr(getattr(self, "native_writer", None), "group_control", None)
            paths = (links.new_zeros(batch_size, width, width) if control is None
                     else control.initial_links(batch_size).clone())
            if (paths.shape != (batch_size, width, width) or paths.device != links.device
                    or paths.dtype != links.dtype):
                raise ValueError("Expected one float32 group-link matrix per stream on the core device")
            return GroupState(**vars(state), pathways=paths, path_trace=torch.zeros_like(paths))
        return state

    def sensory_input(self, token_ids, event):
        words = self.tokens(token_ids).masked_fill((event == Event.TICK)[:, None, None], 0)
        return words + self.event_type(event).unsqueeze(1)

    def enable_batched(self):
        for block in self.blocks:
            if not block.batched:
                grouped.pack(block)
            block.plastic_indices = tuple(i for i, unit in enumerate(block.skills)
                                          if unit[0].weight.requires_grad)

    def addresses(self, words, valid):
        # Learned token embeddings + order-sensitive adjacent associations.
        # Each position sees only its own prefix, even in teacher-forced batches.
        z = F.linear(F.layer_norm(words, (words.size(-1),)), self.observe_projection.weight).float()
        z = F.layer_norm(z, (z.size(-1),))
        previous = F.pad(z[:, :-1], (0, 0, 1, 0))
        features = z + z * previous.roll(1, -1).tanh()
        if valid is not None:
            features = features * valid[..., None]
        address = F.layer_norm(features.cumsum(1), (z.size(-1),)).to(words.dtype)
        return address, F.normalize(self.memory_key(address).float(), dim=-1)

    def propose_memory(self, memory, skill, key, subconscious, event, *, explore=False):
        rows = torch.arange(len(skill), device=skill.device)
        logit = self.write_gate(subconscious).float().squeeze(-1)
        strength = torch.ones_like(logit) if explore else logit.sigmoid()
        strength = strength * (event != Event.TICK) * 0.35
        slot = memory[rows, skill]
        value = F.normalize(self.memory_value(subconscious).float(), dim=-1)
        residual = value - (slot @ key.unsqueeze(-1)).squeeze(-1)
        delta = strength[:, None, None] * residual[..., None] * key[:, None, :]
        candidate = slot + delta
        candidate = candidate / candidate.norm(dim=(-1, -2), keepdim=True).clamp_min(1.0)
        candidate = torch.where((event == Event.TICK)[:, None, None], slot, candidate)
        return memory.index_put((rows, skill), candidate), strength, logit

    def regional_inputs(self, inputs, state, *, words, valid, speech, handoff, turn=None):
        """Shared input computation for live inference and frozen-prefix evaluation."""
        if handoff not in ("auto", "legacy", "direct"):
            raise ValueError("Unknown regional state handoff")
        observation = self.observe_projection(inputs[:, 0])
        # The writer and action heads still see the entire prior state. Each
        # recurrent layer consumes its own history exactly once during speech.
        prior = self.reconsider(observation, state.subconscious)
        context = prior
        expected = state.expected
        if handoff == "auto":
            # A constant event bias is added at every token. Unscaled feedback
            # overwhelms token information after even one previous speech event.
            scaled = torch.where(speech, state.subconscious * SPEECH_FEEDBACK_GAIN, state.subconscious)
            context = self.reconsider(observation, scaled)
            expected = torch.where(speech, expected * SPEECH_FEEDBACK_GAIN, expected)
        if turn is None:
            addresses, keys = self.addresses(words, valid)
        else:
            # The entire message is known only at its last event. Earlier
            # token forecasts always use the causal prefix above.
            if words.shape[:2] != (1, 1) or valid is not None:
                raise ValueError("Turn recall requires one completed message")
            addresses, keys = turn.address[:, None], turn.key[:, None]
        affinity = keys[..., :self.config.skills] * math.sqrt(self.config.memory_width)
        slot = affinity[:, -1].argmax(-1)
        # Query all slots with each evolving prefix without materializing a
        # [batch, time, slots, width, width] tensor.
        candidates = torch.matmul(keys[:, None], state.fast_weights.transpose(-1, -2))
        recalled = (candidates * affinity.softmax(-1).transpose(1, 2).unsqueeze(-1)).sum(1)
        recall = self.memory_to_core(recalled.to(inputs.dtype))
        # Give each region a bias through its available information. All receive tokens.
        language, memory, reasoning, prediction, subconscious, monitor = inputs.chunk(N, dim=-1)
        expected = expected.to(inputs.dtype)
        difference = self.observation_latent(inputs) - expected[:, None]
        if handoff != "direct":
            top = state.recurrence[-1].to(inputs.dtype).chunk(N, -1)[2]
            if handoff == "auto":
                top = top.masked_fill(speech, 0)
            reasoning = reasoning + top[:, None]
        hidden = torch.cat((
            language * 1.5, memory + recall.chunk(N, -1)[1],
            reasoning,
            prediction + self.prediction_input(expected)[:, None],
            subconscious + self.context_input(context)[:, None],
            monitor + self.error_input(difference),
        ), dim=-1) + recall * 0.25
        return hidden, prior, slot, keys, addresses

    def process(self, inputs, state, core_edits, *, words, silenced=None, communicate=True, valid=None, replay=None,
                max_revisions=None, force_revisions=False, speech, handoff="auto", before_reasoning=None,
                after_revision=None, amend_decision=None, group_drives=None, turn=None):
        hidden, prior, slot, keys, addresses = self.regional_inputs(
            inputs, state, words=words, valid=valid, speech=speech, handoff=handoff, turn=turn)
        recurrent, activity, occupancy = [], [], []
        pathways = state.pathways if self.group_paths else None
        for i, block in enumerate(self.blocks):
            edit = None if core_edits is None else core_edits.get(i)
            pattern = None if replay is None else replay[:, :, i]
            hidden, carry, firing, proxy = block(hidden, state.recurrence[i], state.plasticity,
                                                edit, silenced, communicate, pattern, pathways=pathways,
                                                group_drives=group_drives)
            recurrent.append(carry)
            activity.append(firing)
            occupancy.append(proxy)
        # Mask padding only in the training statistic, never mix examples during inference.
        proxy = torch.stack(occupancy, 2)
        if valid is None:
            valid = torch.ones_like(inputs[..., 0], dtype=torch.bool)
        rate = (proxy * valid[..., None, None, None, None]).sum((0, 1, 3)) / (2 * valid.sum().clamp_min(1))
        homeostasis = (rate - 0.30).square().mean()
        initial = self.final_norm(hidden)
        if turn is not None:
            initial = turn.recollect(initial)
            if after_revision is not None:
                raise ValueError("A turn supplies its own recurrent recollection")
            after_revision = turn.recollect
        if before_reasoning is not None:
            # Intervene once, before both the initial draft and its review evidence.
            initial = apply_reasoning_hook("before_reasoning", before_reasoning, initial, valid)
        # Only the selected draft goes to the action, speech and memory heads.
        hooks = {} if after_revision is None else {"after_revision": after_revision}
        if amend_decision is not None:
            hooks["amend_decision"] = amend_decision
        hidden, trace = self.reasoner(initial, valid, max_revisions=max_revisions, force=force_revisions, **hooks)
        return hidden, recurrent, prior, slot, keys[:, -1], homeostasis, torch.stack(activity, 2), trace, addresses[:, -1]

    @staticmethod
    @torch.no_grad()
    def _group_edges(activity, *, per_event, valid=None):
        """Eligibility for a source group and the subsequent recipient change.

        Each block contributes its own outer product. Pooling after the
        product avoids assigning credit between different blocks or tokens.
        The small matrix is shared across depth for the next exchange.
        """
        g = activity.size(-1)
        first, second = activity.float().flatten(-2).unbind(3)
        change = second - first
        if valid is not None:
            change = change * valid[:, :, None, None]
        if not per_event:
            first, change = first.flatten(1, 2), change.flatten(1, 2)
        normalizer = first.size(-2)
        if valid is not None and not per_event:
            normalizer = valid.sum(1).clamp_min(1)[:, None, None] * activity.size(2)
        edges = (change.mT @ first).float() / normalizer
        # Local competition continues to handle each region internally.
        edges.unflatten(-1, (N, g)).unflatten(-3, (N, g)).diagonal(dim1=-4, dim2=-2).zero_()
        return edges

    @staticmethod
    @torch.no_grad()
    def trace(state, activity, valid=None):
        # Eligibility is local to an event and decays between events. No weight
        # change until a signed, independently measured outcome is supplied.
        first, second = activity.float().mean(-1).unbind(3)
        change = second - first
        edges = torch.einsum("btli,btlj->bij", change, first) / math.prod(first.shape[1:3])
        edges.diagonal(dim1=-2, dim2=-1).zero_()
        if isinstance(state, GroupState):
            groups = CustomSerena._group_edges(activity, per_event=False, valid=valid)
            state = replace(state, path_trace=(.85 * state.path_trace + groups).clamp(-1., 1.))
        return replace(state, eligibility=(0.85 * state.eligibility + edges).clamp(-1, 1))

    @staticmethod
    @torch.no_grad()
    def apply_feedback(state, verified_gain):
        """Credit the recent trace once. Keep the prior state for exact rollback."""
        gain = torch.as_tensor(verified_gain, device=state.expected.device, dtype=torch.float32)
        if gain.shape != state.expected.shape[:1] or not torch.isfinite(gain).all():
            raise ValueError("Provide one finite verified gain per stream.")
        delta = 0.1 * gain.clamp(-1, 1)[:, None, None] * state.eligibility
        if isinstance(state, GroupState):
            changes = .1 * gain.clamp(-1, 1)[:, None, None] * state.path_trace
            state = replace(state, pathways=(state.pathways + changes).clamp(-.25, .25),
                            path_trace=torch.zeros_like(state.path_trace))
        return replace(state, plasticity=(state.plasticity + delta).clamp(-0.25, 0.25),
                       eligibility=torch.zeros_like(state.eligibility))

    @torch.no_grad()
    def event_feedback(self, prior, step, error):
        """Bind feedback to the original event, retaining a fading regional trace.

        Error has one value per step or per step and receiving region. The
        writer separately assigns per-synapse credit on its own longer traces.
        """
        if getattr(self.native_writer, "mode", "legacy") == "legacy":
            return self.apply_feedback(step.state, error.flatten(1).mean(1))
        activity = step.activity.float()
        if (error.ndim not in (2, 3) or error.shape[:2] != activity.shape[:2]
                or (error.ndim == 3 and error.size(2) != N) or not error.isfinite().all()):
            raise ValueError("Feedback must match the observation sequence")
        first, second = activity.mean(-1).unbind(3)
        per_event = torch.einsum("btli,btlj->btij", second-first, first) / first.size(2)
        per_event.diagonal(dim1=-2, dim2=-1).zero_()
        trace, links = prior.eligibility, prior.plasticity
        signal = error.float().clamp(-1, 1).reshape(*error.shape[:2], -1, 1)
        for active, signed in zip(per_event.unbind(1), signal.unbind(1), strict=True):
            trace = (.85*trace + active).clamp(-1, 1)
            links = (links + .1*signed*trace).clamp(-.25, .25)
        result = replace(step.state, eligibility=trace, plasticity=links)
        if self.group_paths:
            # Use the incoming trace. step.state already traced the entire
            # window, which would let later tokens receive earlier credit.
            events = self._group_edges(activity, per_event=True)
            if signal.size(2) == N:
                signal = signal.repeat_interleave(activity.size(-1), dim=2)
            tags, paths = prior.path_trace, prior.pathways
            for active, signed in zip(events.unbind(1), signal.unbind(1), strict=True):
                tags = (.85 * tags + active).clamp(-1., 1.)
                paths = (paths + .1 * signed * tags).clamp(-.25, .25)
            result = replace(result, path_trace=tags, pathways=paths)
        return result

    @torch.no_grad()
    def idle(self, state):
        """One bounded internal event, without an external message or a memory write."""
        event = torch.full(state.expected.shape[:1], Event.TICK, device=state.expected.device)
        return self.observe(torch.zeros_like(event[:, None]), event, state, update_memory=False)
