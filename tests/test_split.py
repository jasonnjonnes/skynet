"""Check rule isolation, writable weights, and restart scoring."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
    from safetensors.torch import load_file
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch and Safetensors are optional")
class SplitTests(unittest.TestCase):
    def test_training_and_evaluation_rules_are_disjoint(self):
        from serna.split import TEST_RULES, TRAIN_RULES, cases
        from serna.split_features import INTERRUPTION, TICK

        self.assertFalse(set(TRAIN_RULES) & set(TEST_RULES))
        events, feedback, ready, _ = cases(42, 16, held_out=True)
        self.assertTrue((feedback[events == INTERRUPTION] == -1).all())
        self.assertTrue((feedback[events == TICK] == -1).all())
        self.assertTrue((events[ready] == TICK).all())
        self.assertTrue(ready[:, :, -1].all())
        self.assertFalse(ready[events == INTERRUPTION].any())

    def test_checkpoint_contains_weight_edits_and_clears_runtime_state(self):
        from serna.split import evaluate, train

        with TemporaryDirectory() as directory:
            path = Path(directory) / "scratch.safetensors"
            train("scratch", path, seed=7, steps=1, episodes=3, core_checkpoint=None, controller_checkpoint=None)
            saved = load_file(path)
            self.assertGreater(saved["online.latest"].abs().sum().item(), 0)
            self.assertEqual(saved["fixed.latest"].abs().sum().item(), 0)
            self.assertEqual(
                {key for key in saved if not key.startswith(("model.", "features."))},
                {"online.older", "online.latest", "fixed.older", "fixed.latest"},
            )
            report = evaluate(path)
            self.assertEqual(report["fresh_session"]["online"]["cases_per_skill"], 18)
            self.assertEqual(report["encounter_actions"]["fixed"]["interruptions_left_quiet"][1], 18)
