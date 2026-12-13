"""Check the wake/sleep scheduling and commit gate without loading models."""

import unittest

try:
    import safetensors
    import tokenizers
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "This test requires the optional neural-model dependencies.")
class SleepCycleTests(unittest.TestCase):
    def test_awake_edits_require_improvement_retention_and_jev(self):
        from serna.sleep_loop import Cycle, Review

        cycle = Cycle(patience=4)
        positive = Review(True, (1.0, 1.0))
        veto = Review(False, (1.0, -1.0))
        self.assertFalse(cycle.record("math", 0, improved=True, preserved=False, review=positive))
        self.assertFalse(cycle.record("math", 0, improved=True, preserved=True, review=veto))
        self.assertFalse(cycle.record("math", 0, improved=False, preserved=True, review=positive))
        self.assertEqual(cycle.approvals, {})
        self.assertTrue(cycle.record("math", 0, improved=True, preserved=True, review=positive))
        self.assertEqual(cycle.approvals, {"math": 0})
        self.assertEqual(cycle.consecutive_without_gain, 0)

    def test_stalled_trials_trigger_sleep_and_keep_the_approved_patch(self):
        from serna.sleep_loop import Cycle

        cycle = Cycle(patience=2, approvals={"python": 1})
        with self.assertRaises(RuntimeError):
            cycle.slept()
        for _ in range(2):
            self.assertFalse(cycle.record("python", 0, improved=False, preserved=True, review=None))
        self.assertTrue(cycle.needs_sleep)
        with self.assertRaises(RuntimeError):
            cycle.record("python", 0, improved=False, preserved=True, review=None)
        cycle.slept()
        self.assertEqual(cycle.sleeps, 1)
        self.assertEqual(cycle.approvals, {"python": 1})
        self.assertFalse(cycle.needs_sleep)
