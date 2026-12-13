"""Experience, delayed credit and teacher correction on the regional chat path."""
from dataclasses import dataclass, replace
import math

import torch
from torch.nn import functional as F

from .custom import Event
from .language import _precision
from .receptive_action import teach_actions
from .receptive_data import TOPICS, pair
from .receptive_exam import score
from .studio_regional import RegionalChat
from .verifier_speech import teach


@dataclass
class Experience:
    support: object
    query: object
    decision: object
    margin: float
    omitted_margin: float
    direction: torch.Tensor
    correction: tuple

    @property
    def gain(self):
        return self.margin - self.omitted_margin


@torch.no_grad()
def _question(chat, state, text, layer, record):
    """Save the same pre-GLU activity the ordinary classroom uses."""
    block = chat.model.blocks[layer]
    captured = {}

    def incoming(_, args):
        captured["residual"] = args[0].detach()

    def response(_, args, out):
        captured["pre"] = args[0].detach()
        captured["mixed"] = captured["residual"] + out.detach()

    hooks = (block.register_forward_pre_hook(incoming),
             block.output.register_forward_hook(response))
    try:
        # Last call is the completed MESSAGE event, before any answer.
        step, state, edits = chat._listen(text, state, record=record)
    finally:
        for hook in hooks:
            hook.remove()
    return step, state, edits, captured


@torch.no_grad()
def experience(chat, item, layer):
    """Intervene only on the first completed turn's fast-matrix write.

    The two branches share the same prior read, reaction, speech edits, token
    observations and neural state. Recompute the whole remaining conversation
    in each branch, including any downstream changes to those variables.
    """
    record = []
    _, live = chat.listen(item.facts[0], record=record)
    support = record[0]
    # Native and speech updates are functional. Counts alone mutate in place.
    without = replace(live, native=replace(live.native, fast_weights=support.bank),
                      counts=live.counts.clone())
    for message in item.facts[1:]:
        _, live = chat.listen(message, live)
        _, without = chat.listen(message, without)
    actual, live, edits, captured = _question(chat, live, item.question, layer, record)
    other, without = chat.listen(item.question, without)
    # The labels become available to the grader only after both decisions.
    good, bad = score(chat, actual, live, item.question, item.answer, item.foil)
    raw_good, raw_bad = score(chat, other, without, item.question, item.answer, item.foil)

    def tokens(word):
        ids = chat.tokenizer.encode(" " + word, add_special_tokens=False).ids
        return torch.tensor(ids, device=chat.device, dtype=torch.long)

    target, foil = tokens(item.answer), tokens(item.foil)
    core = chat.model
    direction = core.tokens(target).float().mean(0) - core.tokens(foil).float().mean(0)
    # For a teacher correction, each prediction is conditioned only on the
    # preceding answer pieces. No alternate answer becomes an input.
    h = [actual.hidden[0].float()]
    firing = [actual.activity[0,:,layer,0]]
    native = live.native
    block = core.blocks[layer]
    pre, mixed = [captured["pre"]], [captured["mixed"]]
    residual = []

    def save_response(_, args, out):
        pre.append(args[0].detach())
        mixed.append(residual.pop() + out.detach())

    hooks = (block.register_forward_pre_hook(lambda _, args: residual.append(args[0].detach())),
             block.output.register_forward_hook(save_response))
    try:
        with _precision(chat.device):
            for token in target[:-1]:
                step = core.observe(token.view(1,1), target.new_full((1,), Event.SPEECH),
                                    native, core_edits=edits, update_memory=False)
                native = step.state
                h.append(step.hidden[0].float())
                firing.append(step.activity[0,:,layer,0])
    finally:
        for hook in hooks:
            hook.remove()
    features = dict(pre=torch.cat(pre,1), mixed=torch.cat(mixed,1))
    if layer in edits:
        # Include the live adapter after the projection, before recruitment.
        adapter, scale = edits[layer]
        with _precision(chat.device):
            extra = adapter(features["pre"]) * scale[:, None, None]
        features["mixed"] = features["mixed"] + extra.to(features["mixed"])
    correction = (torch.cat(h), torch.cat(firing), features, target, 0, len(target), layer)
    return Experience(support, record[-1], actual, good-bad, raw_good-raw_bad,
                      direction, correction)


def replay(item):
    """Local differentiable surrogate alongside measured, full-path credit.

    Treat intervening changes as constants. Re-evaluate the actual support
    proposal in the question's memory and recover its contribution to the
    contrast between the two teacher continuations, at every recorded draft.
    No gradient passes through intervening regional blocks or into labels.
    """
    support, query = item.support, item.query
    proposed, decision, _ = support.proposal()
    intervening = query.bank - support.after
    candidate = proposed + intervening
    baseline = support.bank + intervening
    contrasts = []
    for draft in query.drafts:
        diff = query.recall(draft, candidate) - query.recall(draft, baseline)
        contrasts.append((diff * item.direction).sum())
    association = torch.stack(contrasts).mean()
    # Measured causal benefit trains the writer's own estimate. Weight the
    # association loss toward corrections for harmful earlier updates.
    gain = math.tanh(item.gain)
    forecast = decision.expected_gain.mean()
    loss = F.smooth_l1_loss(forecast, forecast.new_tensor(gain))
    return loss + (1. - gain) * F.softplus(-association)


def _changed(params, old):
    return int(torch.stack([(p != prev).sum() for p, prev in zip(params, old, strict=True)]).sum())


@torch.enable_grad()
def sleep(student, experiences):
    """Learn from delayed outcomes. Use the school's existing writer optimizer."""
    core = student.core
    writer = list(student.writer.parameters())
    memory = [p for module in (core.memory_key, core.memory_value, core.memory_to_core,
                               core.write_gate) for p in module.parameters()]
    # Small native memory heads are part of the checkpoint. They have no
    # separate persistent optimizer or cross-chat person-specific tensors.
    opt = torch.optim.Adam(memory, lr=.00008, eps=1.e-6)
    params = writer + memory
    originals = [p.detach().clone() for p in params]
    modes = [p.requires_grad for p in params]
    student.optimizer.zero_grad(set_to_none=True)
    try:
        for p in params:
            p.requires_grad_(True)
        loss = torch.stack([replay(item) for item in experiences]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite delayed memory credit")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        student.optimizer.step()
        opt.step()
    finally:
        student.optimizer.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        for p, mode in zip(params, modes, strict=True):
            p.requires_grad_(mode)
    actions = teach_actions(core, [(x.decision, math.tanh(x.margin)) for x in experiences])
    return dict(loss=float(loss.detach()), norm=float(norm), actions=actions,
                writer_changed=_changed(writer, originals[:len(writer)]),
                memory_changed=_changed(memory, originals[len(writer):]),
                gain=[x.gain for x in experiences], margin=[x.margin for x in experiences],
                omitted_margin=[x.omitted_margin for x in experiences],
                reads=[len(x.query.drafts) for x in experiences])


def practice(student, index, seed=7):
    """Train on one counterbalanced pair, with no updates between the two probes."""
    chat = RegionalChat(student.base)
    items = pair("train", index, seed)
    # Rotate each topic through all layers across successive topic cycles.
    depth = len(student.core.blocks)
    offset = 2*index + index//len(TOPICS)
    records = [experience(chat, item, (offset+i) % depth)
               for i, item in enumerate(items)]
    result = sleep(student, records)
    # Keep direct physical writes to the tied lexicon, regional projections
    # and active GLUs, with confidence learned from observed token outcomes.
    reports, observed = [], []
    for x in records:
        report, trace = student.correct(*x.correction)
        reports.append(report)
        observed.append((trace.features, trace.hits))
    teach(student.verifier, observed, epochs=2)
    tokens = sum(len(chat.tokenizer.encode(text, add_special_tokens=False).ids)
                 for item in items for text in (*item.facts, item.question, " "+item.answer))
    return dict(index=index, topic=items[0].topic, tokens=tokens, sleep=result, corrections=reports)
