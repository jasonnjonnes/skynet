"""Turn-level binding in Serena's native fast weights.

The message representation is computed once, after causal observation. Only
the fast matrices and the usual regional state survive into the next turn.
There is no text index, parser or table of people, roles or answers.
"""
from dataclasses import replace
import math

import torch
from torch.nn import functional as F


def project(layer, x):
    # Keep the small memory circuit in FP32 even on a mixed precision core.
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.linear(x.float(), layer.weight.float(),
                        None if layer.bias is None else layer.bias.float())


def unit(x):
    return F.normalize(x.float(), dim=-1)


class Turn:
    """Single-use computation record, optionally retained until classroom sleep."""
    def __init__(self, core, ids, state):
        self.core = core
        self.bank = state.fast_weights
        # addresses includes both token and ordered adjacent associations.
        # Use the whole turn, including words observed in previous chunks.
        prefix, _ = core.addresses(core.tokens(ids[None]), None)
        # Repeated frames ("A owns X. B owns Y.") can have the same bag
        # of adjacent pairs after swapping A and B. Pool the evolving
        # prefix states as well so the earlier bindings affect the address.
        summary = prefix[:, -1].float() + prefix.float().mean(1)
        self.address = F.layer_norm(summary, (summary.size(-1),))
        self.key = unit(project(core.memory_key, self.address))
        self.drafts = []

    def recall(self, draft, bank):
        """Ask memory again as the latent interpretation of the message changes."""
        core = self.core
        thought = project(core.observe_projection, draft)
        query = unit(unit(project(core.memory_key, self.address))
                     + unit(project(core.memory_value, thought)))
        affinity = query[:, :bank.size(1)] * math.sqrt(query.size(-1))
        values = (bank @ query[:, None, :, None]).squeeze(-1)
        recalled = (affinity.softmax(-1)[..., None] * values).sum(1)
        # A bounded residual. Empty memories contribute exactly zero.
        return torch.tanh(project(core.memory_to_core, recalled * math.sqrt(query.size(-1))))

    def recollect(self, draft, valid=None, iteration=None):
        with torch.autocast(device_type=draft.device.type, enabled=False):
            current = draft[:, -1].float()
            self.drafts.append(current.detach())
            change = self.recall(current, self.bank)
        return draft + change[:, None].to(draft.dtype)

    def proposal(self):
        """Re-evaluable writer call on one recorded, pre-feedback observation."""
        core = self.core
        writer = core.native_writer
        key = unit(project(core.memory_key, self.address))
        value = unit(project(core.memory_value, self.subconscious))
        rows = torch.arange(len(key), device=key.device)
        prior = self.bank[rows, self.slot]
        state = writer.empty(*prior.shape, device=key.device)
        state = replace(state, fast=prior, slow=prior)
        options = {} if self.groups is None else dict(groups=self.groups)
        scale = math.sqrt(key.size(-1))
        candidate, decision = writer(state, (scale*key).tanh(), (scale*value).tanh(), **options)
        gate = project(core.write_gate, self.subconscious).sigmoid()
        updated = torch.lerp(prior, candidate.fast, gate[..., None])
        updated = updated / updated.norm(dim=(-1, -2), keepdim=True).clamp_min(1.)
        return self.bank.index_put((rows, self.slot), updated), decision, gate

    @torch.no_grad()
    def commit(self, step):
        return self.bind(step)

    def bind(self, step):
        """Use the identical write with a live graph during offline training."""
        self.subconscious = step.state.subconscious.float()
        self.slot = step.skill
        self.groups = None
        if getattr(self.core.native_writer, "group_control", None) is not None:
            self.groups = torch.stack(step.group_signals(), -1)[:, -1]
        with torch.autocast(device_type=self.bank.device.type, enabled=False):
            self.after, decision, strength = self.proposal()
        self.estimate = decision.expected_gain.mean()
        return replace(step, state=replace(step.state, fast_weights=self.after),
                       write_strength=strength.flatten())
