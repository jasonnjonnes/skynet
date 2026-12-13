from itertools import combinations
import unittest

import torch

from serna.plastic_lessons import lesson


class PlasticLessonTests(unittest.TestCase):
    def test_shapes_bipolar_values_and_disjoint_inputs(self):
        for drift in (False, True):
            data = lesson(127, batch=9, bits=5, steps=23, probes=9, drift=drift, noise=.25)
            self.assertEqual(set(data), {"x", "y", "query", "answer", "clean"})
            for name, value in data.items():
                size = 9 if name in ("query", "answer") else 23
                self.assertEqual(value.shape, (9, size, 5))
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(value.abs().eq(1).all())
            states = torch.cat((data["x"], data["query"]), dim=1)
            same = (states[:, None] == states[:, :, None]).all(-1)
            self.assertTrue(same.sum(-1).eq(1).all())

    def test_deterministic_local_rng_and_matched_budgets(self):
        before = torch.random.get_rng_state()
        a = lesson(23, noise=.2)
        b = lesson(23, noise=.2)
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]))
        self.assertFalse(torch.equal(a["x"], lesson(24)["x"]))
        short = lesson(23, steps=4, noise=.2)
        for key in ("x", "y", "clean"):
            self.assertTrue(torch.equal(short[key], a[key][:, :4]))
        for key in ("query", "answer"):
            self.assertTrue(torch.equal(short[key], a[key]))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_noise_is_confined_to_observed_next_states(self):
        clean = lesson(71)
        noisy = lesson(71, noise=1.)
        self.assertTrue(torch.equal(clean["y"], clean["clean"]))
        self.assertTrue(torch.equal(noisy["y"], -clean["y"]))
        for key in ("x", "query", "clean", "answer"):
            self.assertTrue(torch.equal(clean[key], noisy[key]))
        partial = lesson(71, noise=.3)
        errors = partial["y"] != partial["clean"]
        self.assertTrue(errors.any() and not errors.all())
        shifted = lesson(71, noise=.3, drift=True)
        self.assertTrue(torch.equal(errors, shifted["y"] != shifted["clean"]))

    def assert_laws(self, states, outputs):
        # Reconstruct the multiplier of each next-state bit without private indices.
        bits = states.size(-1)
        choices = []
        for out in range(bits):
            others = [states[..., i] for i in range(bits) if i != out]
            pairs = [a * b for a, b in combinations(others, 2)]
            one = torch.ones_like(others[0])
            basis = torch.stack([one, -one, *others, *[-x for x in others],
                                 *pairs, *[-x for x in pairs]], dim=-1)
            multiplier = states[..., out] * outputs[..., out]
            matches = basis.eq(multiplier[..., None]).all(dim=1)
            self.assertTrue(matches.sum(-1).eq(1).all())
            choices.append(matches.long().argmax(-1))
        choices = torch.stack(choices, dim=1)
        changed = choices.ne(0).sum(1)
        self.assertTrue(((changed > 0) & (2 * changed < bits)).all())
        return choices

    def test_full_truth_tables_use_all_five_effect_types(self):
        data = lesson(937, batch=96, steps=48, probes=16)
        states = torch.cat((data["x"], data["query"]), 1)
        outputs = torch.cat((data["y"], data["answer"]), 1)
        kinds = self.assert_laws(states, outputs)
        # For six bits each output has five possible inputs and ten pairs.
        for start, end in ((1, 2), (2, 7), (7, 12), (12, 22), (22, 32)):
            self.assertTrue(((kinds >= start) & (kinds < end)).any())

    def test_drift_uses_the_new_law_at_query(self):
        original = lesson(828, steps=31, probes=33)
        shifted = lesson(828, steps=31, probes=33, drift=True)
        for key in ("x", "query"):
            self.assertTrue(torch.equal(original[key], shifted[key]))
        self.assertTrue(torch.equal(original["y"][:, :15], shifted["y"][:, :15]))
        # More than half of the 64 states uniquely distinguish these signed products.
        states = torch.cat((shifted["x"][:, 15:], shifted["query"]), dim=1)
        def law(data):
            return self.assert_laws(states, torch.cat((data["y"][:, 15:], data["answer"]), dim=1))
        self.assertTrue((law(original) != law(shifted)).any(-1).all())

    def test_sizes_and_bounds(self):
        self.assertEqual(lesson(1, steps=0)["x"].shape, (16, 0, 6))
        for options in (dict(batch=0), dict(bits=2), dict(bits=17), dict(steps=-1),
                        dict(probes=0), dict(steps=57), dict(noise=-.1), dict(noise=1.01)):
            with self.assertRaises(ValueError):
                lesson(1, **options)
