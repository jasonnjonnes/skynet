import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.custom import CustomSerena, Event, SerenaConfig
from serna.event_eval import metrics
from serna.feedback_gate import SEEDS, evaluate, feedback, fit, measure, run_loaded


class TinyTokenizer:
    def get_vocab_size(self):
        return 128


class FeedbackGateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(107)
        self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
        self.cache = {split + ".ids": torch.randint(1, 128, (16, 192)) for split in ("train", "test")}

    def test_prefix_decisions_ignore_continuations_and_match_actual_intervention(self):
        ids = self.cache["test.ids"][:8]
        x, _, scores = measure(self.model, self.cache["train.ids"], 128)
        gain = scores["muted"][:, 0] - scores["always_on"][:, 0]
        heads = [fit(x, gain, seed) for seed in SEEDS]
        _, pred, paired = measure(self.model, ids, 128, heads)
        changed = ids.clone()
        changed[:, 64:] = ids[:, 64:].roll(1, 0)
        _, after, _ = measure(self.model, changed, 128, heads)
        torch.testing.assert_close(pred, after, rtol=0, atol=0)

        # Verify the exact binary reuse against a forward pass with mixed
        # decisions, including preservation of recurrence and fast weights.
        decisions = torch.arange(8).remainder(2).bool()
        event = torch.full((8,), Event.SPEECH)
        first = self.model.observe(ids[:, :64], event, self.model.initial_state(8), handoff="direct").state
        carry = feedback(first, decisions[:, None])
        self.assertIs(carry.fast_weights, first.fast_weights)
        self.assertIs(carry.recurrence, first.recurrence)
        hidden = self.model.observe(ids[:, 64:128], event, carry, update_memory=False).hidden
        actual = metrics(self.model, hidden, ids[:, 65:129], 128)
        expected = torch.where(decisions[:, None], paired["always_on"], paired["muted"])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_no_oracle_and_correct_gain_sign(self):
        scores = dict(always_on=torch.tensor([[2., .2]] * 8), muted=torch.tensor([[1., .6]] * 8))
        pred = torch.tensor([[1., -1.] * 4] * len(SEEDS))
        result = evaluate(pred, scores)
        self.assertEqual(result["gated"]["nll"], 1.5)
        self.assertEqual(result["gated_minus_control"]["always_on"]["mean"], -.5)
        self.assertEqual(result["gated_minus_control"]["muted"]["mean"], .5)
        self.assertEqual(result["gated_minus_control"]["shuffled_decisions"]["mean"], 0.)

    def test_end_to_end_frozen_model_and_fresh_output(self):
        original = {k: p.clone() for k, p in self.model.state_dict().items()}
        rng = torch.get_rng_state()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "gate.json"
            with torch.inference_mode():
                result = run_loaded(self.model, self.cache, TinyTokenizer(), path)
            self.assertEqual(result, json.loads(path.read_text()))
            self.assertEqual(result["training_documents"], 16)
            self.assertEqual(result["test_documents"], 16)
            for domain in ("dialogue", "stories"):
                scores = result["scores"][domain]
                self.assertEqual(scores["targets"], 512)
                self.assertEqual([h["seed"] for h in scores["heads"]], list(SEEDS))
                self.assertEqual(set(scores["controls"]),
                                 {"always_on", "muted", "shuffled", "fixed_half", "shuffled_decisions"})
            with self.assertRaises(FileExistsError):
                run_loaded(self.model, self.cache, TinyTokenizer(), path)
            self.cache["test.ids"][0] = self.cache["train.ids"][0]
            with self.assertRaisesRegex(ValueError, "Repeated"):
                run_loaded(self.model, self.cache, TinyTokenizer(), path.with_name("bad.json"))
        torch.testing.assert_close(torch.get_rng_state(), rng)
        for k, p in self.model.state_dict().items():
            torch.testing.assert_close(p, original[k], atol=0, rtol=0)
