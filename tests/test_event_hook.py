import unittest

import torch

from serna.custom import CustomSerena, SerenaConfig
from serna.events import consecutive
from serna.learning import LanguageUpdate


class RecordingBank:
    def __init__(self):
        self.calls = []

    def loss(self, expected, tokens, mask, domain):
        active = mask.any(1)
        loss = (torch.nn.functional.softplus(expected[:, 0]) * active).sum()
        self.calls.append((domain, tokens, mask, loss.detach()))
        return loss, active.sum()


class EventHookTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = CustomSerena(SerenaConfig.tiny())
        self.x = torch.randint(1, 100, (2, 14))
        self.x[1, 6:] = 0
        self.bank = RecordingBank()

    def test_bank_scores_only_later_chunks_and_preserves_prediction_gradients(self):
        mask = self.x.ne(0)
        seq = consecutive(self.model, self.x, mask, 6, event_bank=self.bank, domain="stories")
        self.assertEqual(len(self.bank.calls), 2)
        for start, (domain, tokens, valid, _) in zip((6, 12), self.bank.calls):
            self.assertEqual(domain, "stories")
            torch.testing.assert_close(tokens, self.x[:, start:start + 6])
            torch.testing.assert_close(valid, mask[:, start:start + 6])
        self.assertEqual(seq.transitions.dtype, torch.long)
        self.assertEqual(seq.transitions.item(), 2)
        torch.testing.assert_close(seq.prediction_error, sum(call[3] for call in self.bank.calls))
        seq.prediction_error.backward()
        self.assertGreater(self.model.predictor[2].weight.grad.count_nonzero().item(), 0)

    def test_training_uses_actual_domain_and_reports_mean_over_valid_transitions(self):
        learner = LanguageUpdate(self.model, .001, groups=0, event_length=6, event_bank=self.bank)
        for task in ("dialogue", "story", "comprehension"):
            learner.update(self.x, self.x.roll(-1, 1), 128, 0, task)
        self.assertEqual([call[0] for call in self.bank.calls], ["dialogue"] * 2 + ["stories"] * 2)
        report = learner.report()["consecutive"]
        self.assertEqual(report["updates"], 2)
        self.assertEqual(report["transitions"], 4)
        self.assertNotIn("mean_cosine_error", report)
        self.assertAlmostEqual(report["mean_contrastive_loss"],
                               sum(float(call[3]) for call in self.bank.calls) / 4, places=6)
        self.assertIn("contrastive loss", learner.event_progress())

    def test_default_and_disabled_events(self):
        with self.assertRaises(ValueError):
            LanguageUpdate(self.model, .001, groups=0, event_bank=self.bank)
        learner = LanguageUpdate(self.model, .001, groups=0, event_length=6)
        reference = consecutive(self.model, self.x, self.x.ne(0), 6)
        learner.update(self.x, self.x.roll(-1, 1), 128, 0)
        report = learner.event_report()
        self.assertNotIn("mean_contrastive_loss", report)
        self.assertAlmostEqual(report["mean_cosine_error"],
                               float(reference.prediction_error.detach() / reference.transitions))
        self.assertIn("latent error", learner.event_progress())
