from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import torch

from serna.circuit_panels import pack, unpack
from serna.custom import CustomSerena, SerenaConfig
from serna.skill_progress import (
    GROUPS, WRITER_GROUPS, _exam, _laws, _outcome, _writer_exam, evaluate,
    prime, study, summarize, writer_curve,
)
from serna.world_skills import WorldSkills


class TraceNet(torch.nn.Module):
    """Only the chosen outcomes enter this model. Keep every call for audit."""
    def __init__(self):
        super().__init__()
        self.sub = torch.nn.Dropout().eval()
        self.skills = WorldSkills("unit-test", minimum=4, memory=False, compose=False)
        self.calls = []
        self.offers = []
        self.promotions = []

    def empty(self, n):
        self.calls.append((self.skills, []))
        return self.calls[-1][1]

    def observe(self, state, x, y, table):
        assert not torch.is_grad_enabled() and not self.training
        state.append((x.clone(), y.clone()))
        return state, None

    def promote(self, state, table, q, truth):
        self.promotions.append((q, truth))
        return {"episodes": len(q)}

    def options(self, state, x, table):
        self.offers.append(x.clone())
        # Always take the last remaining option, even if stop scores higher.
        scores = torch.arange(x.size(1)+1).float().expand(len(x), -1)
        return scores, scores[:, :-1]

    def predict(self, state, q, table):
        return torch.zeros_like(q)


class SkillProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.net = TraceNet()
        self.bank = self.net.skills
        self.table = torch.zeros(1)

    def test_disjoint_support_promotion_and_exams(self):
        seen = []
        for phase in ("A", "B", "A2"):
            x, y, q, truth = study(3217, 12, phase)
            self.assertEqual(x.shape, (12, 32, 12))
            self.assertEqual(q.shape, (12, 16, 12))
            seen.extend([pack(x).flatten(), pack(q).flatten()])
        x, y, q, truth = _exam(3217, 12)
        seen.extend([pack(x).flatten(), pack(q).flatten()])
        self.assertEqual(torch.cat(seen).unique().numel(), 3600)
        self.assertTrue(torch.equal(truth, _exam(3217, 12)[3]))
        self.assertFalse(torch.equal(truth, _exam(3218, 12)[3]))
        with self.assertRaises(ValueError):
            study(phase="compound")
        with self.assertRaises(ValueError):
            study(n=14)

    def test_writer_curve_fixed_support_no_retrieval_and_independent_score(self):
        x, y, q, truth = _writer_exam(175, 3)
        self.assertEqual(torch.cat((pack(x), pack(q)), 1).unique().numel(), 12*48)
        self.assertFalse(torch.equal(x, _writer_exam(176, 3)[0]))
        rec = writer_curve(self.net, self.table, seed=175, n=3)
        self.assertEqual(rec["budgets"], [4, 8, 12, 16])
        self.assertIs(self.net.skills, self.bank)
        bank, calls = self.net.calls[0]
        self.assertIsNot(bank, self.bank)
        self.assertTrue(bank.compose)
        self.assertEqual(len(bank.library), 0)
        self.assertEqual(len(calls), 4)
        self.assertTrue(torch.equal(torch.cat([a for a, b in calls], 1), x))
        self.assertTrue(torch.equal(torch.cat([b for a, b in calls], 1), y))
        self.assertFalse(self.net.offers or self.net.promotions)
        for name, correct in zip(WRITER_GROUPS, (q == truth).all(-1).split(3), strict=True):
            self.assertEqual(rec[name]["accuracy"], [correct.double().mean().item()]*4)
            for score in rec[name]["logscore"]:
                self.assertAlmostEqual(score, -0.69314718)
        self.net.skills = None
        self.assertEqual(rec, writer_curve(self.net, self.table, seed=175, n=3))
        self.assertIsNone(self.net.skills)
        json.dumps(rec, allow_nan=False)

    def test_genuine_compound_and_conflicting_rules(self):
        indices, signs, _ = _laws(3217, 4)
        x = unpack(torch.arange(4096)).expand(4, -1, -1)
        a = _outcome(x, indices, signs, "familiar")
        b = _outcome(x, indices, signs, "conflict")
        self.assertTrue(((a != b).sum(-1) == 1).all())
        for phase, group in (("A", "familiar"), ("B", "conflict"), ("A2", "familiar")):
            u, v, q, truth = study(3217, 4, phase)
            self.assertTrue(torch.equal(_outcome(u, indices, signs, group), v))
            self.assertTrue(torch.equal(_outcome(q, indices, signs, group), truth))
        change = _outcome(x, indices, signs, "compound") != x
        # Every compound output actually depends on three different inputs.
        flipped = [(change[:, torch.arange(4096) ^ (1 << i)] != change).any(1)
                   for i in range(12)]
        arity = torch.stack(flipped).sum(0)
        self.assertTrue(((arity == 3).sum(1) == 3).all())
        self.assertTrue(((arity == 0).sum(1) == 9).all())

    def test_prime_uses_only_designated_study(self):
        self.assertEqual(prime(self.net, self.table, n=3, phase="B"), {"episodes": 3})
        x, y, q, truth = study(n=3, phase="B")
        bank, calls = self.net.calls[0]
        self.assertIs(bank, self.bank)
        self.assertEqual(len(calls), 8)
        for j, expected in enumerate((x, y)):
            self.assertTrue(torch.equal(torch.cat([c[j] for c in calls], 1), expected))
        self.assertTrue(torch.equal(self.net.promotions[0][0], q))
        self.assertTrue(torch.equal(self.net.promotions[0][1], truth))
        self.assertTrue(self.net.training)
        self.assertFalse(self.net.sub.training)

    def test_paired_observations_and_no_exam_feedback(self):
        rec = evaluate(self.net, self.table, n=4)
        x, y, q, truth = _exam(3217, 4)
        self.assertIs(self.net.skills, self.bank)
        self.assertEqual(self.net.promotions, [])
        self.assertEqual(len(self.net.calls), 4)
        self.assertTrue(self.net.training)
        self.assertFalse(self.net.sub.training)
        for i, offered in enumerate(self.net.offers):
            self.assertTrue(torch.equal(offered, x[:, 4:20-i]))
        for i in (0, 1):
            original, observed = self.net.calls[i]
            fresh, replay = self.net.calls[i+2]
            self.assertIs(original, self.bank)
            self.assertIsNot(fresh, original)
            self.assertEqual(fresh.minimum, original.minimum)
            self.assertEqual(fresh.space, original.space)
            self.assertFalse(fresh.memory)
            self.assertFalse(fresh.compose)
            for active, control in zip(observed, replay, strict=True):
                for a, b in zip(active, control, strict=True):
                    self.assertTrue(torch.equal(a, b))
            support = torch.cat([a for a, _ in observed], 1)
            self.assertEqual(support.shape, (12, 8, 12))
            self.assertTrue((pack(support).sort().values.diff() > 0).all())
            if i == 0:
                self.assertTrue(torch.equal(support[:, 4:], x[:, -4:].flip(1)))
        expected = (q == truth).all(-1).view(3, 4, 32).double().mean((1, 2))
        for j, group in enumerate(GROUPS):
            self.assertEqual(rec[group]["active"], [expected[j].item()] * 5)
        with patch("serna.skill_progress._exam", return_value=(x, y, q, -truth)):
            other = evaluate(self.net, self.table, n=4)
        self.assertNotEqual(rec, other)
        for i in range(4):
            for ab, cd in zip(self.net.calls[i][1], self.net.calls[i+4][1], strict=True):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(ab, cd, strict=True)))
        json.dumps(rec, allow_nan=False)

    def test_failed_exam_restores_bank_and_modes(self):
        def fail_when_empty(state, q, table):
            return torch.full_like(q, 0 if self.net.skills is self.bank else float("nan"))
        self.net.predict = fail_when_empty
        with self.assertRaises(FloatingPointError):
            evaluate(self.net, self.table, n=1)
        self.assertIs(self.net.skills, self.bank)
        self.assertTrue(self.net.training)
        self.assertFalse(self.net.sub.training)

    def test_real_tiny_learner_replays_populated_bank_without_promoting(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(61523)
            core = CustomSerena(replace(SerenaConfig.tiny(), width=96))
            core.attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(64).eval().requires_grad_(False)
            table = net.encoder.base.cues
            bank = net.bind_library(table)
            # Arbitrary practice weights ensure both retrieval paths execute
            # even when the untrained mock checkpoint promotes no entries.
            for kind in ("memory", "skill"):
                w = torch.randn(1, 12, 79)
                if kind == "skill":
                    w[:, 1:] = 0
                bank.library.store(kind, "fixture", w.flatten(), w)
            prime(net, table, n=2)
            size = len(bank.library)
            self.assertEqual(evaluate(net, table, n=2), evaluate(net, table, n=2))
            self.assertEqual(writer_curve(net, table, seed=933, n=2),
                             writer_curve(net, table, seed=933, n=2))
            self.assertIs(net.skills, bank)
            self.assertEqual(len(bank.library), size)

    def test_recovery_separates_regained_items_from_replacement_wins(self):
        start = evaluate(self.net, self.table, n=1)
        records = []
        for mask in (0, 7, 1, 11):
            rec = deepcopy(start)
            rec["familiar"]["random"][-1] = mask.bit_count()/32
            rec["familiar"]["correct"]["random"] = [mask]
            records.append(rec)
        result = summarize(records, reference=1)
        ret = result["familiar"]["retention"]["random"]
        self.assertEqual(ret["trough"], 2)
        self.assertEqual(ret["dip"], 2/32)
        self.assertEqual(ret["recovered"], 3)
        self.assertEqual(ret["paired"][-1], dict(losses=1, wins=1, regained=1))
        self.assertIsNone(result["familiar"]["retention"]["active"]["recovered"])
        self.assertIsNone(summarize(records[:3], 1)["familiar"]["retention"]["random"]["recovered"])
        records[0]["seed"] += 1
        with self.assertRaises(ValueError):
            summarize(records)


if __name__ == "__main__":
    unittest.main()
