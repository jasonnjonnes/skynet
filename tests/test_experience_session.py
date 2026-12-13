"""CPU integration checks for delayed grading and regional writer replay.

Votes and grades are scripted where needed to exercise each policy. The
regional network, online writer, eligibility scaling and sleep gradients run.
"""
import math
import unittest
from unittest.mock import Mock, patch

import torch

from serna.custom import CustomSerena, Event, REGIONS, SerenaConfig
from serna.experience_sleep import Probes
from serna.teacher_exam import broadcast
from serna.verification import Review


class ExperienceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(719)
            self.core = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        self.core.eval().requires_grad_(False)
        self.core.enable_batched()
        self.core.verifier.ready.fill_(True)
        self.core.verifier.threshold.zero_()
        self.system = self.core.verified_learner(64)
        self.answers = {"first": 32, "second": 33, "third": 34}

    def session(self, mode="provisional", **kwargs):
        def check(attempt, grade):
            if self.answers.get(attempt.key) == grade:
                return grade, "trusted"
            return None
        return self.system.experience_session(check, "tiny", "test", mode=mode, **kwargs)

    def attempt(self, session, key="first", *, right=False, column=0):
        logits = torch.zeros(64)
        logits[self.answers[key] if right else 7] = 5.
        activity = torch.zeros(len(REGIONS), self.system.bridge.inputs)
        activity[:, column] = -2.
        attempt = session.predict(key, logits, activity=activity)
        # The owner may reuse its buffers while waiting for the teacher.
        activity.zero_()
        logits.zero_()
        return attempt

    def read(self, ids, memory, *, differentiable=False):
        n = len(ids)
        return self.system.read(
            ids, torch.full((n,), Event.SPEECH), self.core.initial_state(n),
            broadcast(memory, n), update_memory=False, handoff="direct",
            differentiable=differentiable)[1]

    def lesson(self, mark, grade):
        self.assertEqual(mark.target, grade)
        cue = 4 + list(self.answers).index(mark.attempt.key)
        def reader(i):
            ids = torch.tensor([[1, cue, i + 12, 24]])
            return lambda memory: self.read(ids, memory)
        return [(reader(i), torch.tensor([grade])) for i in range(4)]

    def resolve(self, session, attempt):
        return session.correct(attempt.ticket, self.answers[attempt.key], self.lesson)

    def probes(self, key="new"):
        ids = torch.tensor([[1, 8, 12, 24], [1, 9, 13, 24]])
        def read(memory):
            return self.read(ids, memory, differentiable=True).logits
        old_answer = int(read(None)[1].argmax())
        return Probes((key, "old"), (False, True), read, torch.tensor([35, old_answer]))

    def test_out_of_order_grades_keep_original_forecast_and_direction(self):
        s = self.session()
        first = self.attempt(s)
        second = self.attempt(s, "second", right=True)
        original = s.confidence(first.ticket)
        second_probability = s.confidence(second.ticket)
        with self.assertRaises(ValueError):
            self.attempt(s)
        forbidden = Mock(side_effect=AssertionError("unverified lesson"))
        with self.assertRaises(ValueError):
            s.correct(first.ticket, 63, forbidden)
        self.assertFalse(s.window)
        self.assertFalse(s.active.fast.count_nonzero())
        self.resolve(s, second)
        self.assertEqual(s.confidence(first.ticket), original)
        self.resolve(s, first)
        self.assertEqual([e.ticket for e in s.window], [second.ticket, first.ticket])
        self.assertAlmostEqual(s.window[0].signal, 1 - second_probability)
        self.assertAlmostEqual(s.window[1].signal, -original)
        self.assertGreater(s.window[0].signal, 0)
        self.assertLess(s.window[1].signal, 0)
        with self.assertRaises(ValueError):
            s.correct(first.ticket, 32, forbidden)
        forbidden.assert_not_called()

    def test_cluster_activity_scales_writes_and_preserves_protected_regions(self):
        sessions = [self.session(), self.session()]
        for column, s in enumerate(sessions):
            self.resolve(s, self.attempt(s, column=column))
            for i, name in enumerate(REGIONS):
                if name in ("subconscious", "monitor"):
                    for field in s.active.tensors():
                        self.assertFalse(field[i].count_nonzero())
                else:
                    self.assertEqual(s.active.count[i].item(), 4)
        # Only the sign-independent magnitude of activity differs. The active
        # column should get four times the edit of the resting column.
        for field in ("fast", "slow"):
            x, y = (getattr(s.active, field) for s in sessions)
            self.assertGreater(x[..., 0].abs().sum().item(), 0.)
            torch.testing.assert_close(x[..., 0], 4 * y[..., 0])
            torch.testing.assert_close(4 * x[..., 1], y[..., 1])
            torch.testing.assert_close(x[..., 2:], y[..., 2:])

    def test_reject_and_defer_are_advisory_outside_immediate_control(self):
        for rejected in (True, False):
            vote = Review(torch.full((1, 4), .45), torch.tensor([False]),
                          torch.tensor([rejected]), torch.tensor([not rejected]))
            with patch.object(self.core.verifier, "review", return_value=vote):
                for mode in ("immediate", "accumulate", "provisional"):
                    with self.subTest(mode=mode, rejected=rejected):
                        s = self.session(mode)
                        old = tuple(t.clone() for t in s.active.tensors())
                        mark, result = self.resolve(s, self.attempt(s))
                        self.assertIs(result, vote)
                        self.assertFalse(mark.correct)
                        if mode == "immediate":
                            self.assertFalse(s.learned)
                            torch.testing.assert_close(s.active.tensors(), old, rtol=0, atol=0)
                        else:
                            self.assertEqual(s.learned, {"first"})
                            self.assertTrue(s.active.fast.count_nonzero())
                            self.assertTrue(s.active.slow.count_nonzero())

    def test_reset_discards_provisional_state_and_tickets(self):
        s = self.session()
        self.resolve(s, self.attempt(s))
        pending = self.attempt(s, "second")
        s.reset()
        self.assertFalse(s.learned)
        self.assertFalse(s.window)
        self.assertFalse(s.book.pending)
        self.assertFalse(any(t.count_nonzero() for t in s.active.tensors()))
        with self.assertRaises(ValueError):
            self.resolve(s, pending)
        with self.assertRaises(ValueError):
            s.sleep(self.probes())

    def test_sleep_uses_disjoint_checks_and_gates_promotion(self):
        s = self.session()
        self.resolve(s, self.attempt(s))
        pending = self.attempt(s, "second")
        cue = torch.tensor([1., 0.])
        forbidden = Mock(side_effect=AssertionError("premature exam"))
        with self.assertRaises(RuntimeError):
            s.promote("memory", "example", cue, forbidden)
        forbidden.assert_not_called()
        for key in ("first", "second"):
            with self.assertRaises(ValueError):
                s.sleep(self.probes(key), adapt=False)
        self.assertEqual(len(s.window), 1)
        s.sleep(self.probes(), adapt=False)
        self.assertIs(s.system.optimizer, self.core.native_writer)
        for overlap in ("new", pending.key):
            with self.assertRaises(ValueError):
                s.promote("memory", "example", cue, lambda _: {overlap: ("transfer", True, .95)})
        self.assertIsNone(s.library.lookup("memory", "example"))
        self.resolve(s, pending)
        self.assertEqual(len(s.window), 1)

    def test_mistake_can_earn_positive_writer_credit_before_top_choice_changes(self):
        # The target remains second. An edit improves its probability and
        # keeps the established answer, whether the online vote used it or not.
        def partial(memory):
            score = -.5 if memory.fast.count_nonzero() else -1.
            return torch.tensor([[score, 0.], [1., 0.]])
        checks = Probes(("new", "old"), (False, True), partial, torch.tensor([0, 0]))
        self.core.verifier.threshold.fill_(1.)
        for mode in ("provisional", "immediate"):
            s = self.session(mode)
            self.resolve(s, self.attempt(s))
            self.assertLess(s.window[0].signal, 0.)
            report = s.sleep(checks, adapt=False)
            self.assertGreater(report["credits"][0], 0.)
            self.assertFalse(report["isolated"])
            self.assertEqual(bool(s.active.fast.count_nonzero()), mode == "provisional")

    def test_one_decline_remains_provisional_even_in_both_memory_states(self):
        for loses_both in (False, True):
            s = self.session()
            self.resolve(s, self.attempt(s))
            s.sleep(self.probes(), adapt=False)
            self.resolve(s, self.attempt(s, "second"))
            def regression(memory):
                fast = torch.equal(memory.fast, s.active.fast)
                slow = torch.equal(memory.fast, s.active.slow)
                score = -1. if fast or (slow and loses_both) else 1.
                return torch.tensor([[-1., 0.], [score, 0.]])
            checks = Probes(("probe", "known"), (False, True), regression, torch.tensor([0, 0]))
            report = s.sleep(checks, adapt=False)
            self.assertEqual(bool(report["lost_retention"]), loses_both)
            self.assertFalse(report["isolated"])
            self.assertEqual(report["development"]["status"], "pending")
            self.assertIn("second", s.learned)

    def test_multistep_recovery_and_sustained_loss_use_the_same_original_state(self):
        for recover in (False, True):
            s = self.session()
            origin = tuple(t.clone() for t in s.active.tensors())
            for i, key in enumerate(("first", "second", "third")):
                self.resolve(s, self.attempt(s, key))
                def check(memory):
                    edited = bool(memory.fast.count_nonzero())
                    # Temporary loss under both memories, followed by either
                    # sustained harm or recovery and substantial new gains.
                    regressed = edited and not (recover and i == 2)
                    return torch.tensor([[5. if edited else -5., 0.],
                                         [-1. if regressed else 1., 0.]])
                p = Probes((f"practice-{i}", "known"), (False, True), check, torch.tensor([0, 0]))
                report = s.sleep(p, adapt=False)
                if i < 2:
                    self.assertFalse(report["isolated"])
                    self.assertEqual(report["development"]["credit"], 0.)
            self.assertEqual(report["isolated"], not recover)
            if recover:
                self.assertEqual(report["evidence"]["recovery"], 1.)
                self.assertEqual(report["development"]["status"], "promote")
                self.assertEqual(len(s.learned), 3)
            else:
                self.assertEqual(report["reference"]["lost"], ["known"])
                self.assertEqual(report["development"]["status"], "isolate")
                self.assertFalse(s.learned)
                torch.testing.assert_close(s.active.tensors(), origin, rtol=0, atol=0)

    def test_differentiable_sleep_trains_only_a_local_writer(self):
        s = self.session()
        initial = {k: v.clone() for k, v in self.core.state_dict().items()}
        self.resolve(s, self.attempt(s))
        self.resolve(s, self.attempt(s, "second"))
        self.assertFalse(s.active.fast.requires_grad)
        report = s.sleep(self.probes())
        self.assertEqual(len(report["credits"]), 2)
        self.assertTrue(all(math.isfinite(x) for x in report["credits"]))
        self.assertFalse(s.window)
        local = s.system.optimizer
        self.assertIsNot(local, self.core.native_writer)
        self.assertIs(self.system.optimizer, self.core.native_writer)
        self.assertFalse(any(p.requires_grad for p in local.parameters()))
        self.assertTrue(any(not torch.equal(p, q) for p, q in
                            zip(local.parameters(), self.core.native_writer.parameters(), strict=True)))
        self.assertFalse(any(p.grad is not None for p in self.core.parameters()))
        torch.testing.assert_close(initial, self.core.state_dict(), rtol=0, atol=0)
        # Reset clears experience but keeps the writer trained on these keys.
        s.reset()
        self.assertIs(s.system.optimizer, local)
        with self.assertRaises(ValueError):
            s.promote("memory", "example", torch.tensor([1., 0.]),
                      lambda _: {"old": ("retention", True, .95)})
        restarted = self.session(writer=local)
        self.assertFalse(restarted.active.fast.count_nonzero())
        self.assertIsNot(restarted.system.optimizer, local)
        torch.testing.assert_close(restarted.system.optimizer.state_dict(), local.state_dict())
