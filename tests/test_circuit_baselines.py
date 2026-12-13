import unittest

import torch

from serna.circuit_baselines import fit, predict
from serna.subconscious import effect, features


ARMS = ("copy", "lookup", "majority", "nearest", "ridge", "rules")


class CircuitBaselineTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(317)

    def signs(self, *dims):
        return torch.randint(2, (*dims, 12), generator=self.rng).float() * 2 - 1

    def test_lookup_last_observation_and_majority_edit_fallback(self):
        x = torch.ones(2, 3, 12)
        x[:, 1, 0] = -1
        y = x.clone()
        y[:, :2, 3] *= -1
        y[0, 2, 5] *= -1
        y[1, 2, 7] *= -1
        q = torch.stack((x[:, 0], x[:, 1], -x[:, 0]), dim=1)
        expected = torch.stack((y[:, 2], y[:, 1], q[:, 2]), dim=1)
        torch.testing.assert_close(fit("copy", x, y)(q), q)
        torch.testing.assert_close(fit("lookup", x, y)(q), expected)
        expected[:, 2, 3] *= -1
        torch.testing.assert_close(fit("majority", x, y)(q), expected)

    def test_hamming_nearest_transfers_edits_and_breaks_ties_per_bit(self):
        x = torch.ones(1, 3, 12)
        x[0, 0, 0] = x[0, 1, 1] = -1
        x[0, 2] = -1
        y = x.clone()
        y[0, :2, 2] *= -1
        y[0, 1, 4] *= -1
        q = torch.ones(1, 2, 12)
        q[0, 1, 1] = q[0, 1, 5] = -1
        expected = q.clone()
        expected[0, :, 2] *= -1
        expected[0, 1, 4] *= -1
        torch.testing.assert_close(fit("nearest", x, y)(q), expected)

    def test_ridge_matches_regularized_primal_at_both_widths(self):
        for n in (1, 8, 90):
            x, y, q = (self.signs(2, length).double() for length in (n, n, 7))
            model = fit("ridge", x, y)
            phi = features(x)
            gram = phi.mT @ phi + .1 * torch.eye(79, dtype=x.dtype)
            expected = torch.linalg.solve(gram, phi.mT @ effect(x, y)).mT
            self.assertEqual(model.weights.shape, (2, 12, 79))
            torch.testing.assert_close(model.weights, expected, rtol=1e-9, atol=1e-10)
            torch.testing.assert_close(model(q), predict(model.weights, q))
            torch.testing.assert_close(model(q)[:, 0], predict(model.weights, q[:, 0]))

    def test_rules_recover_signed_constants_singletons_and_pairs(self):
        def next_state(x):
            y = x.clone()
            y[..., 0] = -x[..., 0]
            y[..., 1] *= x[..., 3]
            y[..., 2] *= -x[..., 6] * x[..., 10]
            return y

        x = self.signs(2, 96)
        q = self.signs(2, 64)
        model = fit("rules", x, next_state(x))
        self.assertEqual(model.weights.shape, (2, 12, 79))
        torch.testing.assert_close(model(q), next_state(q))
        torch.testing.assert_close(predict(model.weights, q), next_state(q))

    def test_rule_ensemble_matches_explicit_signed_candidates(self):
        x, y, q = self.signs(2, 4), self.signs(2, 4), self.signs(2, 11)
        x[0, 2:] = x[0, :2]
        y[0, 2:] = -y[0, :2]
        candidates = torch.cat((features(x), -features(x)), -1)
        votes = torch.cat((features(q), -features(q)), -1)
        matches = (candidates[:, :, None] == effect(x, y)[..., None]).sum(1)
        tied = matches == matches.amax(-1, keepdim=True)
        result = torch.where((votes @ tied.float().mT) > 0, -q, q)
        self.assertTrue(torch.equal(result[0], q[0]))
        torch.testing.assert_close(fit("rules", x, y)(q), result)

    def test_fits_are_independent_of_other_worlds_and_later_buffer_changes(self):
        for name in ARMS:
            with self.subTest(name=name):
                x, y = self.signs(3, 9), self.signs(3, 9)
                q = torch.cat((x, self.signs(3, 5)), dim=1)
                model = fit(name, x, y)
                expected = model(q)
                torch.testing.assert_close(expected[1:2], fit(name, x[1:2], y[1:2])(q[1:2]))
                self.assertTrue((expected.abs() == 1).all())
                x.neg_()
                y.neg_()
                torch.testing.assert_close(model(q), expected)

    def test_invalid_support_and_unknown_baseline(self):
        x = self.signs(2, 3)
        with self.assertRaises(ValueError):
            fit("unknown", x, x)
        with self.assertRaises(ValueError):
            fit("ridge", x[:, :0], x[:, :0])
        with self.assertRaises(ValueError):
            fit("lookup", x, x[:1])
