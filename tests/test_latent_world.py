from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
import random
import unittest
from unittest.mock import patch

from serna.latent_world import ACTIONS, SIZE, TEST_FAMILIES, TRAIN_FAMILIES, World, main


FAMILIES = TRAIN_FAMILIES + TEST_FAMILIES


def columns(world):
    return tuple(world.signature()[i::ACTIONS] for i in range(ACTIONS))


class LatentWorldTests(unittest.TestCase):
    def test_repeatability_and_local_randomness(self):
        before = random.getstate()
        for family in FAMILIES:
            world = World(family, 71)
            signature = world.signature()
            world.step(1)
            self.assertIsInstance(signature, tuple)
            self.assertEqual(world.signature(), signature)
            self.assertEqual(World(family, 71).signature(), signature)
            self.assertGreater(len({World(family, seed).signature() for seed in range(10)}), 1)
        self.assertEqual(random.getstate(), before)

    def test_reset_step_and_signature_order(self):
        for family in FAMILIES:
            for seed in range(20):
                world = World(family, seed)
                observed = []
                for state in range(SIZE):
                    for action in range(ACTIONS):
                        self.assertEqual(world.reset(state), state)
                        end = world.step(action)
                        self.assertIn(end, range(SIZE))
                        observed.append(end)
                self.assertEqual(tuple(observed), world.signature())
                self.assertEqual(len(set(columns(world))), ACTIONS)

    def test_rollout_is_independent_of_live_state(self):
        actions = (2, 0, 1, 2, 2, 0, 1)
        for family in FAMILIES:
            world, reference = World(family, 42), World(family, 42)
            world.reset(5)
            for start in range(SIZE):
                self.assertEqual(world.rollout(start, []), start)
                reference.reset(start)
                for action in actions:
                    end = reference.step(action)
                self.assertEqual(world.rollout(start, iter(actions)), end)
            self.assertEqual(world.step(1), world.signature()[5 * ACTIONS + 1])

    def test_family_constraints(self):
        for seed in range(48):
            for rule in columns(World("shuffle", seed)):
                self.assertCountEqual(rule, range(SIZE))
            for rule in columns(World("cycle", seed)):
                state, visited = 0, set()
                for _ in range(SIZE):
                    visited.add(state)
                    state = rule[state]
                self.assertEqual((len(visited), state), (SIZE, 0))
            for rule in columns(World("mirror", seed)):
                for state, destination in enumerate(rule):
                    self.assertNotEqual(destination, state)
                    self.assertEqual(rule[destination], state)
            for rule in columns(World("funnel", seed)):
                self.assertTrue(1 < len(set(rule)) < SIZE)

    def test_grid_is_a_relabelled_subset_of_compass_moves(self):
        # Try every assignment of observable labels to the six grid cells.
        grids = []
        for a, b, c, d, e, f in permutations(range(SIZE)):
            labels = (a, b, c, d, e, f)
            directions = ((a, b, c, a, b, c), (d, e, f, d, e, f),
                          (a, a, b, d, d, e), (b, c, c, e, f, f))
            grids.append({tuple(move[labels.index(i)] for i in range(SIZE)) for move in directions})
        worlds = [World("grid", seed) for seed in range(512)]
        self.assertGreaterEqual(len({w.signature() for w in worlds}), 150)
        for world in worlds:
            moves = set(columns(world))
            self.assertTrue(any(moves <= grid for grid in grids))

    def test_invalid_inputs_have_no_side_effects(self):
        with self.assertRaises(ValueError):
            World("unknown", 10)
        world = World("cycle", 10)
        world.reset(4)
        for bad, error in ((-1, ValueError), (SIZE, ValueError), (False, TypeError), (1.2, TypeError)):
            with self.assertRaises(error):
                world.reset(bad)
            with self.assertRaises(error):
                world.rollout(bad, ())
        for bad, error in ((-1, ValueError), (ACTIONS, ValueError), (True, TypeError), ("0", TypeError)):
            with self.assertRaises(error):
                world.step(bad)
            with self.assertRaises(error):
                world.rollout(1, [2, bad])
        self.assertEqual(world.step(0), world.signature()[4 * ACTIONS])

    def test_console_only_reports_observations(self):
        buffer = StringIO()
        inputs = ["reset 4", "step 3", "signature", "step 2", "quit"]
        with patch("builtins.input", side_effect=inputs), redirect_stdout(buffer):
            main(["--family", "mirror", "--seed", "37"])
        world = World("mirror", 37)
        states = [s for s in buffer.getvalue().splitlines() if s.startswith("State ")]
        self.assertEqual(states, ["State 0", "State 4", f"State {world.rollout(4, [2])}"])
        self.assertNotIn(str(world.signature()), buffer.getvalue())
