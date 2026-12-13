import random
import unittest

import numpy as np
import torch

from serna.circuit_world import ACTIONS, BITS, FAMILIES, CircuitWorld


STATES = 1 << BITS


class CircuitWorldTests(unittest.TestCase):
    def test_deterministic_local_rng_and_signatures(self):
        before = random.getstate()
        signatures = set()
        for family in FAMILIES:
            for seed in (5, 17):
                a, b = CircuitWorld(family, seed), CircuitWorld(family, seed)
                signatures.add(a.signature())
                a.step(3)
                self.assertEqual(a.signature(), b.signature())
                self.assertTrue(np.array_equal(a.table().numpy(), b.table().numpy()))
        self.assertEqual(len(signatures), 2 * len(FAMILIES))
        self.assertEqual(before, random.getstate())

    def test_action_constraints_from_complete_truth_tables(self):
        # Recover dependencies from observable transitions, without inspecting rules.
        states = np.arange(STATES, dtype=np.int64)
        for family in FAMILIES:
            tensor = CircuitWorld(family, 414).table()
            self.assertEqual(tensor.shape, (4096, 24))
            self.assertEqual(tensor.dtype, torch.long)
            self.assertEqual(tensor.device.type, "cpu")
            table = tensor.numpy()
            self.assertGreaterEqual(table.min(), 0)
            self.assertLess(table.max(), STATES)
            self.assertEqual(len({col.tobytes() for col in table.T}), ACTIONS)
            for column in table.T:
                delta = states ^ column
                changed = int(np.bitwise_or.reduce(delta))
                self.assertIn(changed.bit_count(), (2, 3))
                for output in range(BITS):
                    if not changed & (1 << output):
                        continue
                    toggled = (delta & (1 << output)) != 0
                    inputs = [i for i in range(BITS)
                              if not np.array_equal(toggled, toggled[states ^ (1 << i)])]
                    self.assertNotIn(output, inputs)
                    self.assertEqual(len(inputs), 1 if family == "switch" else 2)
                    if family == "coupled":
                        # Exactly one of four signed input patterns enables the flip.
                        self.assertEqual(int(toggled.sum()), STATES // 4)
                    else:
                        # Changing either input must reverse a switch or parity test.
                        for i in inputs:
                            self.assertTrue(np.array_equal(~toggled, toggled[states ^ (1 << i)]))

    def test_scalar_steps_and_rollout_match_table(self):
        for family in FAMILIES:
            world = CircuitWorld(family, 99)
            table = world.table().numpy()
            actions = list(range(ACTIONS)) + [0, 5, 5, 7]
            for start in (0, 1, 125, 0x555, 0xAAA, STATES - 1):
                self.assertEqual(world.reset(start), start)
                self.assertEqual(world.rollout(start, []), start)
                expected = start
                for action in actions:
                    expected = int(table[expected, action])
                self.assertEqual(world.rollout(start, iter(actions)), expected)
                live = start
                for action in actions:
                    live = int(table[live, action])
                    self.assertEqual(world.step(action), live)
                self.assertEqual(live, expected)

    def test_evaluator_calls_cannot_mutate_the_world(self):
        world = CircuitWorld("coupled", 12)
        world.reset(3000)
        table = world.table()
        expected = int(table[3000, 21])
        table[3000, 21] = -1
        world.rollout(2047, (3, 0, 8))
        self.assertEqual(world.step(21), expected)
        self.assertEqual(int(world.table()[3000, 21]), expected)

    def test_invalid_inputs_leave_live_state_intact(self):
        with self.assertRaises(ValueError):
            CircuitWorld("unknown", 1)
        world = CircuitWorld("relay", 5)
        world.reset(71)
        for bad, error in ((-1, ValueError), (STATES, ValueError), (1.5, TypeError), (False, TypeError)):
            with self.assertRaises(error):
                world.reset(bad)
            with self.assertRaises(error):
                world.rollout(bad, [])
        for bad, error in ((-1, ValueError), (ACTIONS, ValueError), ("2", TypeError), (True, TypeError)):
            with self.assertRaises(error):
                world.step(bad)
            with self.assertRaises(error):
                world.rollout(1, [3, bad])
        self.assertEqual(world.step(9), world.rollout(71, [9]))
