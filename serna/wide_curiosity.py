"""Does a new circuit outcome change Serena's own action choice?"""
import random

import torch

from .circuit_panels import MAX_TRAIN, PAIRS, SEED, WORLDS
from .circuit_score import bootstrap
from .circuit_world import ACTIONS, BITS, FAMILIES, CircuitWorld
from .custom import Action, Event
from .language import _precision


def _pair(number):
    """Two outcomes of one button, using only its first 16 support starts.

    Reproduce the support permutation from circuit_panels.make without
    materializing the transition table or looking up any exam outcomes.
    """
    world = CircuitWorld(FAMILIES[number % len(FAMILIES)], SEED + number)
    bit = 1 << random.Random(SEED*7+number).randrange(BITS)
    gen = torch.Generator().manual_seed(SEED*19+number)
    half = torch.arange(1 << BITS)
    half = half[(half & bit) == 0][torch.randperm(1 << (BITS-1), generator=gen)]
    half ^= torch.randint(2, half.shape, generator=gen)*bit
    rest = half[ACTIONS*PAIRS:]
    pool = torch.cat((rest, rest ^ bit))
    ids = torch.randperm(len(pool), generator=gen)[:ACTIONS*MAX_TRAIN]
    action = number % ACTIONS
    starts = pool[ids.view(ACTIONS, MAX_TRAIN)[action, :16]].tolist()
    first = None
    for start in starts:
        world.reset(start)
        value = world.step(action)
        if first is None:
            first = value
        elif first != value:
            return first, value
    raise RuntimeError("Need two distinct outcomes for a counterbalanced trial")


def _actions(step):
    scores = step.action_logits.float()
    if scores.shape != (len(step.action), len(Action)) or not scores.isfinite().all():
        raise ValueError("Expected all six finite action logits")
    if not torch.equal(step.action, scores.argmax(-1)):
        raise RuntimeError("Action choice was overridden")
    # One trial of each kind for each history. Keep the pairing intact.
    return scores.softmax(-1).view(-1, 2, len(Action)).cpu(), step.action.view(-1, 2).cpu()


def _summarize(rows):
    probabilities, actions = [torch.cat(items) for items in zip(*rows)]
    inquiry = (actions == Action.INVESTIGATE) | (actions == Action.ASK)
    mass = probabilities[..., Action.INVESTIGATE] + probabilities[..., Action.ASK]

    def summary(i):
        return dict(n=len(actions),
                    probability={a.name: float(probabilities[:, i, a].double().mean()) for a in Action},
                    counts={a.name: int((actions[:, i] == a).sum()) for a in Action},
                    inquiry_rate=float(inquiry[:, i].double().mean()),
                    inquiry_probability=float(mass[:, i].double().mean()))

    # The independent unit is one world. Average the two histories before
    # resampling within families. A probability increase need not flip an action.
    change = (mass[:, 1].double()-mass[:, 0]).view(-1, 2).mean(-1)
    paired = dict(inquiry_probability=bootstrap(change),
                  switched=int((actions[:, 1] != actions[:, 0]).sum()),
                  gained_inquiry=int((~inquiry[:, 0] & inquiry[:, 1]).sum()),
                  lost_inquiry=int((inquiry[:, 0] & ~inquiry[:, 1]).sum()))
    return summary(0), summary(1), paired


@torch.no_grad()
def native_probe(model, inputs, *, offset=18000):
    """Compare AAA→A and AAA→B, then BBB→B and BBB→A, plus one idle tick.

    Each row carries only the ordinary model state, including session-local
    fast memory. The simulator never sees or executes a suggested action.
    """
    embedding = model.tokens.weight
    if (model.training or inputs.shape != (1 << BITS, 1, model.config.width)
            or inputs.device != embedding.device or inputs.dtype != embedding.dtype
            or not inputs.isfinite().all() or type(offset) is not int
            or offset < 0 or offset % len(FAMILIES)):
        raise ValueError("Need an eval model, aligned panel and complete OUTCOME embeddings")
    n = WORLDS * len(FAMILIES)
    pairs = torch.tensor([_pair(offset+i) for i in range(n)], device=inputs.device)
    outcomes, idle = [], []
    with _precision(inputs.device):
        for chunk in pairs.split(24):
            history = inputs[chunk.flatten()]
            event = torch.full((len(history),), Event.OUTCOME, device=inputs.device)
            state = model.initial_state(len(history))
            for _ in range(3):
                state = model.observe_inputs(history, event, state).state
            order = chunk[:, [0, 1, 1, 0]].flatten()
            step = model.observe_inputs(inputs[order], event.repeat_interleave(2), state.repeat_pairs())
            outcomes.append(_actions(step))
            idle.append(_actions(model.idle(step.state)))
    repeat, changed, paired = _summarize(outcomes)
    idle_repeat, idle_changed, idle_paired = _summarize(idle)
    return dict(worlds=n, offset=offset, history_length=3, repeat=repeat, changed=changed,
                paired=paired, idle_repeat=idle_repeat, idle_changed=idle_changed, idle_paired=idle_paired)
