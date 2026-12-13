"""Small deterministic worlds whose transition rules must be learned by acting."""

import argparse
import operator
import random


SIZE = 6
ACTIONS = 3
TRAIN_FAMILIES = ("shuffle", "cycle")
TEST_FAMILIES = ("mirror", "funnel", "grid")


def _rule(family, rng):
    if family == "funnel":
        # Condition on a collision, excluding the trivial constant function.
        while True:
            rule = tuple(rng.randrange(SIZE) for _ in range(SIZE))
            if 1 < len(set(rule)) < SIZE:
                return rule

    order = rng.sample(range(SIZE), SIZE)
    if family == "shuffle":
        return tuple(order)
    rule = [0] * SIZE
    if family == "cycle":
        for src, dst in zip(order, order[1:] + order[:1]):
            rule[src] = dst
    elif family == "mirror":
        for a, b in zip(order[::2], order[1::2]):
            rule[a], rule[b] = b, a
    return tuple(rule)


def _grid_move(state, direction):
    row, col = divmod(state, 3)
    dr, dc = direction
    row, col = row + dr, col + dc
    return 3 * row + col if 0 <= row < 2 and 0 <= col < 3 else state


def _transitions(family, rng):
    if family == "grid":
        directions = rng.sample(((-1, 0), (1, 0), (0, -1), (0, 1)), ACTIONS)
        rules = [tuple(_grid_move(s, d) for s in range(SIZE)) for d in directions]
    else:
        rules = []
        while len(rules) < ACTIONS:
            rule = _rule(family, rng)
            if rule not in rules:
                rules.append(rule)

    # Use one consistent change of coordinates at both ends of every edge.
    labels = rng.sample(range(SIZE), SIZE)
    rng.shuffle(rules)
    table = [0] * (SIZE * ACTIONS)
    for state in range(SIZE):
        for action, rule in enumerate(rules):
            table[labels[state] * ACTIONS + action] = labels[rule[state]]
    return tuple(table)


def _index(value, limit, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    value = operator.index(value)
    if not 0 <= value < limit:
        raise ValueError(f"{name} must be between 0 and {limit - 1}")
    return value


class World:
    """A deterministic state machine. Only reset and step are learner operations."""

    def __init__(self, family, seed):
        if family not in TRAIN_FAMILIES + TEST_FAMILIES:
            raise ValueError(f"Unknown world family {family!r}")
        self._table = _transitions(family, random.Random(operator.index(seed)))
        self._state = 0

    def reset(self, start: int) -> int:
        self._state = _index(start, SIZE, "start")
        return self._state

    def step(self, action: int) -> int:
        action = _index(action, ACTIONS, "action")
        self._state = self._table[self._state * ACTIONS + action]
        return self._state

    def rollout(self, start: int, actions) -> int:
        """Evaluator only. Simulate from start without changing the live state."""
        state = _index(start, SIZE, "start")
        for action in actions:
            state = self._table[state * ACTIONS + _index(action, ACTIONS, "action")]
        return state

    def signature(self) -> tuple[int, ...]:
        """Evaluator only. Return immutable, state-major transitions for deduplication."""
        return self._table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=TRAIN_FAMILIES + TEST_FAMILIES, default="shuffle")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    world = World(args.family, args.seed)
    help_text = f"Use reset 0..{SIZE-1}, step 0..{ACTIONS-1}, or quit."
    print(help_text)
    print("State", world.reset(0))
    while True:
        try:
            command = input("> ").lower().split()
        except (EOFError, KeyboardInterrupt):
            break
        if command in (["quit"], ["exit"]):
            break
        if len(command) != 2 or command[0] not in ("reset", "step"):
            print(help_text)
            continue
        operation = world.reset if command[0] == "reset" else world.step
        try:
            print("State", operation(int(command[1])))
        except ValueError as error:
            print(error)


if __name__ == "__main__":
    main()
