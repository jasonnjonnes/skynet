"""A hidden circuit with twelve binary devices and twenty-four opaque buttons.

State IDs use bit zero for the least significant device. Every button evaluates
its conditions against the same pre-action state and toggles devices together.
"""

import hashlib
import operator
import random

import numpy as np
import torch


BITS = 12
ACTIONS = 24
FAMILIES = ("switch", "relay", "coupled")
_STATES = 1 << BITS


def _button(family, rng):
    effects = []
    outputs = rng.sample(range(BITS), rng.choice((2, 3)))
    for output in sorted(outputs):
        others = [i for i in range(BITS) if i != output]
        inputs = rng.sample(others, 1 if family == "switch" else 2)
        mask = sum(1 << i for i in inputs)
        pattern = rng.getrandbits(BITS) & mask
        # For XOR, complementary inputs have the same parity. A single signed
        # switch or a conjunction of two signed inputs accepts only one pattern.
        alternate = pattern ^ mask if family == "relay" else pattern
        effects.append((1 << output, mask, min(pattern, alternate), max(pattern, alternate)))
    return tuple(effects)


def _advance(state, button):
    """The same calculation handles a scalar state and all evaluator states."""
    result = state
    for bit, mask, first, second in button:
        inputs = state & mask
        enabled = (inputs == first) | (inputs == second)
        result = result ^ (bit * enabled)
    return result


def _checked(value, limit, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    value = operator.index(value)
    if not 0 <= value < limit:
        raise ValueError(f"{name} must be between 0 and {limit - 1}")
    return value


class CircuitWorld:
    """Use reset and step for interaction. Other methods are evaluator-only."""

    def __init__(self, family, seed):
        if family not in FAMILIES:
            raise ValueError(f"Unknown circuit family {family!r}")
        rng = random.Random(operator.index(seed))
        buttons = []
        while len(buttons) < ACTIONS:
            button = _button(family, rng)
            if button not in buttons:
                buttons.append(button)
        self._buttons = tuple(buttons)
        self._state = 0

    def reset(self, state: int) -> int:
        self._state = _checked(state, _STATES, "state")
        return self._state

    def step(self, action: int) -> int:
        button = self._buttons[_checked(action, ACTIONS, "action")]
        self._state = _advance(self._state, button)
        return self._state

    def rollout(self, start: int, actions) -> int:
        """Evaluate a sequence without touching the live state."""
        state = _checked(start, _STATES, "start")
        for action in actions:
            state = _advance(state, self._buttons[_checked(action, ACTIONS, "action")])
        return state

    def signature(self) -> str:
        """Return an opaque digest of the canonical rules for deduplication."""
        return hashlib.sha256(repr(self._buttons).encode("ascii")).hexdigest()

    def table(self) -> torch.LongTensor:
        """Build an independent CPU table indexed by state, then action."""
        states = np.arange(_STATES, dtype=np.int64)
        return torch.from_numpy(np.stack([_advance(states, b) for b in self._buttons], axis=1))
