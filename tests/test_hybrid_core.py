"""Prove the hybrid writes come from local synapses, without a gradient oracle."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna.hybrid_core import forecast_delta
from serna.subconscious import effect
from serna.world_development import examples
from tests.test_base import tiny_base


@contextmanager
def no_optimization():
    with ExitStack() as ctx:
        for obj, name in [(torch.linalg, "solve"), (torch.autograd, "grad"),
                          (torch.autograd, "backward"), (torch.Tensor, "backward")]:
            ctx.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
        yield


class HybridCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make_base(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1983)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            return base

    def test_zero_slow_proposal_removes_all_language_and_predictor_edits(self):
        base = self.make_base()
        def retain(memory, decision):
            return replace(memory, slow=torch.zeros_like(memory.slow))
        with no_optimization(), patch.object(base.net.writer, "consolidate", side_effect=retain):
            self.assertEqual(base.learn_text("sky is blue", per_region=8)["changed"], 0)
            self.assertEqual(base.learn(*self.lesson())["weights"], 0)

    def test_language_direct_write_and_rollback_on_refresh_error(self):
        base = self.make_base()
        weight = base.core.blocks[-1].output.weight
        initial = weight.clone()
        with no_optimization():
            with patch.object(base, "refresh", side_effect=[RuntimeError("failure"), None]):
                with self.assertRaisesRegex(RuntimeError, "failure"):
                    base.learn_text("sky is blue", per_region=8)
            self.assertTrue(torch.equal(initial, weight))
            result = base.learn_text("sky is blue", per_region=8)
        self.assertEqual(result["method"], "direct_writer")
        self.assertEqual(result["verifier"]["tokens"], 3)
        self.assertGreater(result["changed"], 0)
        self.assertLessEqual(result["changed"], 4*8)
        self.assertEqual(int((weight != initial).sum()), result["changed"])
        self.assertLessEqual(float((weight-initial).abs().max()), .002001)

    def test_delayed_teacher_keeps_prediction_trace_and_affects_the_core(self):
        def trial(mute):
            base = self.make_base()
            teacher = base.teacher()
            early = teacher.predict("sky is")
            later = teacher.predict("sea is")
            trace = teacher._pending[early["ticket"]].eligibility
            self.assertFalse(torch.equal(trace, teacher._pending[later["ticket"]].eligibility))
            with no_optimization():
                teacher.correct(later["ticket"], " green", per_region=8)
                if mute:
                    trace.zero_()
                reply = teacher.correct(early["ticket"], " blue", per_region=8)
            self.assertTrue(reply["study"]["delayed_feedback"])
            self.assertEqual(int(teacher.counts.sum()), 2)
            self.assertFalse(teacher._pending)
            return base.core.blocks[-1].output.weight.clone()
        self.assertFalse(torch.equal(trial(False), trial(True)))

    @staticmethod
    def lesson():
        x, y, q, t, _ = examples(114, 2, 7, "cpu", "stable")
        return x[:1, :8], y[:1, :8], q[:1, :8], (-q*t)[:1, :8]

    def test_native_projection_replay_defers_fitting_until_sleep(self):
        base = self.make_base()
        coach = base.net.foundation
        before = coach.weights()
        policy = [p.clone() for p in coach.policy.parameters()]
        with no_optimization():
            result = base.learn(*self.lesson())
        self.assertGreater(result["weights"], 0)
        self.assertEqual(result["method"], "direct_writer")
        self.assertLessEqual(result["live_max"], .000251)
        self.assertEqual((result["replay_mix"], result["sleep_steps"]), ("half", 1))
        self.assertLessEqual(result["sleep_max"], .000251)
        self.assertLessEqual(result["max_total"], .000501)
        delta = coach.weights() - before
        torch.testing.assert_close(delta, coach.axes @ (coach.axes.T @ delta), atol=1.e-6, rtol=1.e-5)
        self.assertIn("credit", coach.replay[-1])
        for old, new in zip(policy, coach.policy.parameters()):
            self.assertTrue(torch.equal(old, new))
        with patch.object(coach, "reinforce", wraps=coach.reinforce) as reinforce:
            base.sleep(updates=1)
            reinforce.assert_called_once()

    def test_late_check_answers_never_supply_native_update_directions(self):
        first, second = self.make_base(), self.make_base()
        x, y, q, truth = self.lesson()
        alternative = truth.clone()
        alternative[:, 4:].neg_()
        with no_optimization():
            first.learn(x, y, q, truth)
            second.learn(x, y, q, alternative)
        self.assertTrue(torch.equal(first.net.foundation.weights(), second.net.foundation.weights()))
        self.assertFalse(torch.equal(first.net.foundation.replay[-1]["credit"],
                                     second.net.foundation.replay[-1]["credit"]))

    def test_single_stream_cannot_supply_its_own_mentor_targets(self):
        base = self.make_base()
        coach = base.net.foundation
        x,y,q,t = self.lesson()
        item = coach.lesson(base.net, base.table, x, y, q, t)
        self.assertTrue(torch.equal(item["signs"], effect(x,y)))
        self.assertFalse(item["signals"][..., [4,9]].count_nonzero())

    def test_replay_can_balance_different_sizes_of_committed_lessons(self):
        base = self.make_base()
        coach = base.net.foundation
        x,y,*_ = self.lesson()
        old = dict(x=x.expand(3,-1,-1), signs=-effect(x,y).expand(3,-1,-1))
        new = dict(x=x, signs=effect(x,y))
        def delta(items, mode):
            return forecast_delta(coach,base.net.writer,items,guided=False,replay_mix=mode)
        a, b = delta([old],"current"), delta([new],"current")
        self.assertFalse(torch.equal(a,b))
        torch.testing.assert_close(delta([old,new],"stream"), (a*3+b)/4)
        torch.testing.assert_close(delta([old,old,new],"lesson"), (a*2+b)/3)
        torch.testing.assert_close(delta([old,old,new],"half"), (a+b)/2)
        torch.testing.assert_close(delta([old,new],"current"), b)
