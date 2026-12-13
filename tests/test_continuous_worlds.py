"""Audit matched continuous histories, independent probes and task order."""
from collections import Counter
from itertools import permutations, product
import unittest

import torch

from serna.continuous_worlds import LANES, NEW, PAIRS, SEEDS, curriculum, law


class ContinuousWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.pairs = [(curriculum(i), curriculum(i, different=True)) for i in range(len(SEEDS))]

    def test_only_source_focal_outcomes_differ(self):
        for matched, different in self.pairs:
            self.assertEqual([w.stage for w in matched], ["source", "analog", "challenge"] * 6)
            for a, b in zip(matched, different, strict=True):
                self.assertEqual(a.stage, b.stage)
                for key in ("x", "q", "roles", "active"):
                    self.assertTrue(torch.equal(getattr(a, key), getattr(b, key)), key)
                for key in ("y", "truth"):
                    changed = getattr(a, key) != getattr(b, key)
                    if a.stage == "source":
                        sensors = changed.any(1)
                        expected = torch.zeros_like(sensors).scatter_(1, a.active[:, :1], True)
                        self.assertTrue(torch.equal(sensors, expected))
                    else:
                        self.assertFalse(changed.any())
                if a.stage == "source":
                    self.assertTrue(all(x != y for x,y in zip(a.laws, b.laws, strict=True)))
                else:
                    self.assertEqual(a.laws, b.laws)

    def test_unseen_states_per_lane_and_global_probe_partition(self):
        powers = 1 << torch.arange(12)
        visible, probes = set(), set()
        for matched, _ in self.pairs:
            def codes(field):
                x = torch.cat([getattr(w, field) for w in matched], 1)
                self.assertTrue((x.abs() == 1).all())
                return (x > 0).long() @ powers
            seen, unseen = codes("x"), codes("q")
            self.assertEqual(seen.shape, (LANES, 18 * 16))
            self.assertEqual(unseen.shape, (LANES, 18 * 32))
            self.assertTrue((torch.cat((seen, unseen), 1).sort().values.diff() > 0).all())
            visible.update(seen.flatten().tolist())
            probes.update(unseen.flatten().tolist())
        self.assertTrue(visible.isdisjoint(probes))

    def test_balanced_focal_support_and_probes(self):
        powers = 1 << torch.arange(4)
        for pair in self.pairs:
            for sequence in pair:
                for w in sequence:
                    self.assertTrue(torch.equal(w.active, w.roles[:, 9:]))
                    self.assertTrue(torch.equal(w.roles.sort().values, torch.arange(12).expand(LANES, -1)))
                    for states, effects, repeats in ((w.x, -w.x*w.y, 1), (w.q, w.truth, 2)):
                        self.assertTrue((effects.abs() == 1).all())
                        slots = w.roles[:, None, :4].expand(-1, states.size(1), -1)
                        codes = (states.gather(2, slots) > 0).long() @ powers
                        expected = torch.arange(16).repeat_interleave(repeats)
                        self.assertTrue((codes.sort().values == expected).all())
                        focal = effects[torch.arange(LANES), :, w.active[:, 0]]
                        self.assertTrue((focal.sum(1) == 0).all())

    def test_analog_mapping_and_latin_square(self):
        self.assertEqual(len(set(SEEDS)), 6)
        self.assertEqual(len(set(NEW)), 6)
        self.assertTrue(set(NEW).isdisjoint(k for _, _, k in PAIRS))
        orders = []
        for matched, _ in self.pairs:
            order = []
            for source, analog, challenge in zip(matched[::3], matched[1::3], matched[2::3], strict=True):
                self.assertEqual(source.laws, analog.laws)
                self.assertEqual(Counter(source.laws), {k: LANES // 3 for _, _, k in PAIRS})
                self.assertTrue((source.roles[:, 0] != analog.roles[:, 0]).all())
                self.assertTrue(torch.equal(source.roles[:, 1:3], analog.roles[:, 1:3]))
                self.assertTrue(torch.equal(source.active[:, 0], analog.active[:, 0]))
                self.assertEqual(len(set(challenge.laws)), 1)
                order.append(challenge.laws[0])
            self.assertCountEqual(order, NEW)
            orders.append(order)
        for column in zip(*orders, strict=True):
            self.assertCountEqual(column, NEW)
        transitions = [pair for order in orders for pair in zip(order, order[1:])]
        self.assertCountEqual(transitions, permutations(NEW, 2))

    def test_challenges_need_all_four_inputs(self):
        inputs = torch.tensor(list(product((-1., 1.), repeat=4)))
        for kind in NEW:
            effects = law(kind, inputs)
            self.assertTrue((effects.abs() == 1).all())
            self.assertEqual(float(effects.sum()), 0.)
            for bit in range(4):
                flipped = inputs.clone()
                flipped[:, bit] *= -1
                self.assertTrue((effects != law(kind, flipped)).any(), (kind, bit))
