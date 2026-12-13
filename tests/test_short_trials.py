import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F

from serna.association_trial import Association, datasets, delta_write, signature
from serna.contrastive import FrozenTarget, diagnostics, ordered_features, pair_loss, schedule
from serna.custom import CustomSerena, SerenaConfig
from serna.event_bank import EventBank
from serna.event_cache import _held_out_rows
from serna.learning import LanguageUpdate
from serna.revision_trial import BLIND_NAMES, augment, revisions


class TrialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        torch.set_num_threads(1)

    def test_split_rejects_any_offset_and_ignores_bos(self):
        cases = {"new": list(range(191)), "prefix": list(range(200, 391)),
                 "late": list(range(400, 591)), "copy": list(range(600, 791))}
        cases["training"] = [3] + cases["prefix"][:63] + cases["late"][127:] + [5]
        tok = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=cases[text]),
                              token_to_id=lambda s: 99)
        held = _held_out_rows({"training", "copy"}, [list(cases)], tok)
        self.assertEqual(list(held), ["new"])
        self.assertEqual(held["new"], [99] + cases["new"])

    def test_same_unigrams_and_bigrams_are_distinguishable(self):
        words = torch.randn(3, 16)
        ids = torch.tensor([[0, 1, 0, 2, 0], [0, 2, 0, 1, 0]])
        def enc(lag):
            return ordered_features(words[ids], torch.ones_like(ids).bool(), lag)
        torch.testing.assert_close(*enc(1).unbind())
        self.assertFalse(torch.allclose(*enc(2).unbind()))

    def test_tie_credit_and_stop_gradient(self):
        gold = torch.eye(8, requires_grad=True)
        late = gold.detach().roll(1, 0).requires_grad_()
        self.assertEqual(diagnostics(torch.ones_like(gold), gold.detach(), late.detach())["top1"], .125)
        self.assertEqual(diagnostics(gold.detach(), gold.detach(), late.detach())["top1"], 1.)
        p = torch.randn_like(gold, requires_grad=True)
        pair_loss(p, gold, late).backward()
        self.assertIsNone(gold.grad)
        self.assertIsNone(late.grad)
        self.assertGreater(p.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            schedule(3, 4, 2, 7)

    def test_bank_ignores_accidental_positives_short_chunks_and_padding(self):
        ids = torch.tensor([[1, 2, 3], [1, 2, 3], [3, 1, 4], [2, 4, 1]])
        target = FrozenTarget(torch.randn(6, 8), torch.zeros(8))
        bank = EventBank(target, ids)
        p = torch.randn(2, 8, requires_grad=True)
        x, mask = ids[:2], torch.tensor([[1, 1, 1], [1, 0, 0]]).bool()
        cost, count = bank.loss(p, x, mask, "dialogue")
        self.assertEqual(cost.item(), 0.)
        self.assertEqual(count.item(), 1)
        cost, count = bank.loss(p, x[:, :2], mask[:, :2], "stories")
        self.assertEqual(count.item(), 0)
        cost, count = bank.loss(p, x, mask, "stories")
        cost.backward()
        self.assertTrue(torch.isfinite(cost))
        self.assertGreater(p.grad[0].norm().item(), 0)
        self.assertEqual(p.grad[1].norm().item(), 0)

    def test_bank_in_real_update(self):
        model = CustomSerena(SerenaConfig.tiny())
        rows = torch.randint(1, 100, (16, 6))
        tgt = FrozenTarget.fit(model.tokens.weight.detach(), model.observation_latent.weight.detach(), rows)
        bank = EventBank(tgt, rows)
        learner = LanguageUpdate(model, .001, groups=0, event_length=6, event_bank=bank)
        learner.update(rows[:4].reshape(2, 12), rows[4:8].reshape(2, 12), 128, 0)
        stats = learner.event_report()
        self.assertGreater(stats["mean_contrastive_loss"], 0)
        self.assertEqual(stats["nonzero_gradient_updates"]["predictor.2.weight"], 1)

    def test_matrix_delta_matches_serial_writes_and_gradients(self):
        k = F.normalize(torch.randn(3, 5, 7), dim=-1).requires_grad_()
        v = torch.randn_like(k, requires_grad=True)
        g = torch.rand(3, 5, 1, requires_grad=True)
        bank = delta_write(k, v, g)
        ref = torch.zeros_like(bank)
        for i in range(k.size(1)):
            key, value = k[:, i:i+1], v[:, i:i+1]
            ref = ref + g[:, i:i+1] * key.transpose(1, 2) @ (value - key @ ref)
        torch.testing.assert_close(ref, bank)
        a = torch.autograd.grad(bank.square().sum(), (k, v, g))
        b = torch.autograd.grad(ref.square().sum(), (k, v, g))
        for actual, expected in zip(a, b):
            torch.testing.assert_close(actual, expected)

    def test_order_control_and_padding(self):
        cache = {"embedding": torch.randn(21, 15), "observe_projection.weight": torch.randn(12, 15)}
        x = torch.tensor([[1, 2, 3], [3, 2, 1]])
        for ordered in (False, True):
            net = Association(cache, 0, ordered=ordered, d=12)
            mem = net.write(x)
            torch.testing.assert_close(mem, net.write(F.pad(x, (0, 3))))
            self.assertEqual(torch.allclose(*mem.unbind(), atol=1e-6), not ordered)

    def test_blind_names_excluded_and_unknown_preserved(self):
        rows, _ = revisions(4567, 64)
        wide = augment(rows, 77)
        held = augment(rows, 5454, blind=True)
        for question, alt, original in zip(held, wide, rows, strict=True):
            names = set(question.question.strip("?").split()).intersection(BLIND_NAMES)
            self.assertEqual(len(names), 1)
            self.assertEqual(names.pop() in question.passage.split(), question.family != "unknown")
            self.assertFalse(set(alt.question.strip("?").split()).intersection(BLIND_NAMES))
            self.assertEqual(alt.answers, original.answers)
            self.assertEqual(question.answers, original.answers)

    def test_binding_splits_and_revision_balance(self):
        rows = datasets(73, 12)
        forbidden = {signature(r) for r in rows["train"] + rows["original"]}
        self.assertFalse(forbidden.intersection(signature(r) for r in rows["fresh"]))
        for i in range(0, len(rows["fresh"]), 4):
            a, b, c, d = rows["fresh"][i:i+4]
            self.assertEqual(a.passage, b.passage)
            self.assertEqual(a.question, c.question)
            self.assertEqual(a.answers, d.answers)
            self.assertNotEqual(a.answers, b.answers)
        train, seen = revisions(1, 12)
        test, both = revisions(2, 12, excluded=seen)
        self.assertEqual(len(both), 24)
        for group in (train[:4], test[:4]):
            self.assertEqual(len(set(q.passage for q in group)), 1)
            self.assertEqual(len(set(q.answers for q in group)), 4)
            self.assertEqual(group[-1].answers, ("unknown",))


if __name__ == "__main__":
    unittest.main()
