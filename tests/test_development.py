"""Pure net-benefit decisions on paired, practice-only evidence."""
from dataclasses import asdict
import json
import unittest

from serna.development import Evidence, assess


class DevelopmentTests(unittest.TestCase):
    def test_relative_weights_and_pending_credit(self):
        for i, expected in enumerate((.30, .25, .20, .15, .10)):
            x = Evidence(*(1. if k == i else 0. for k in range(5)))
            self.assertAlmostEqual(x.score, expected)
            pending = assess([x, x])
            self.assertFalse(pending.approved)
            self.assertEqual(pending.status, "pending")
            self.assertEqual(pending.credit, 0.)
            full = assess([x] * 3)
            self.assertTrue(full.approved)
            self.assertAlmostEqual(full.credit, expected)
            self.assertIn("promote", json.dumps(asdict(full), allow_nan=False))

    def test_recovered_and_unrecovered_declines(self):
        dip = Evidence(.01, .01, -.20, 0., 0.)
        repaired = Evidence(.10, .20, -.01, .08, -.10)
        stagnant = Evidence(0., 0., -.04, 0., 0.)
        self.assertTrue(assess([dip, stagnant, repaired]).approved)
        self.assertEqual(assess([dip, stagnant, stagnant]).status, "hold")
        self.assertEqual(assess([repaired, stagnant, stagnant, stagnant]).status, "hold")
        self.assertEqual(assess([Evidence(0., 0., 0., 0., 0.)] * 3).status, "hold")

    def test_sustained_harm_can_outweigh_other_gains(self):
        mixed = Evidence(.30, .20, -.12, 0., -.01)
        decision = assess([mixed] * 3)
        self.assertGreater(decision.score, 0.)
        self.assertFalse(decision.approved)
        self.assertLess(decision.credit, 0.)
        self.assertEqual(decision.status, "isolate")
        self.assertTrue(assess([mixed] * 3, severe_loss=.15).approved)

    def test_invalid_measurements_and_parameters(self):
        for x in (float("nan"), float("inf"), -1.5, 1.1, False, "0"):
            with self.assertRaises(ValueError):
                Evidence(0., 0., x, 0., 0.)
        for kw in (dict(window=True), dict(window=1), dict(severe_loss=0.),
                   dict(severe_loss=float("nan")), dict(severe_loss=1.1)):
            with self.assertRaises(ValueError):
                assess([], **kw)
        with self.assertRaises(TypeError):
            assess([None])
