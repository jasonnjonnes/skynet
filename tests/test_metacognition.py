from dataclasses import replace
import unittest

import torch

from serna.learning_evidence import GradeBook
from serna.metacognition import AnswerMonitor


class AnswerMonitorTests(unittest.TestCase):
    def setUp(self):
        self.book = GradeBook(lambda _, target: (target, "teacher") if target is not None else None)
        self.monitor = AnswerMonitor()

    def attempt(self, key, domain="math"):
        return self.book.predict(domain, key, torch.tensor([.8, .2]).log())

    def test_delayed_signals_refer_to_the_original_prediction(self):
        a, b = self.attempt("a"), self.attempt("b")
        first = self.monitor.predict(a)
        second = self.monitor.predict(b)
        with self.assertRaises(ValueError):
            self.monitor.predict(a)
        self.assertEqual(self.monitor.resolve(self.book.resolve(b.ticket, 1)), -second)
        self.assertLess(self.monitor.estimate(a), first)
        self.assertEqual(self.monitor.resolve(self.book.resolve(a.ticket, 0)), 1.-first)
        other = self.attempt("a", "language")
        self.assertAlmostEqual(self.monitor.estimate(other), other.confidence)

    def test_unresolved_unrelated_or_replayed_marks_cannot_fit(self):
        a = self.attempt("a")
        original = self.monitor.predict(a)
        with self.assertRaises(ValueError):
            self.book.resolve(a.ticket, None)
        mark = self.book.resolve(a.ticket, 1)
        for invalid in [replace(mark, attempt=replace(a)), replace(mark, correct=True),
                        replace(mark, source="")]:
            with self.assertRaises(ValueError):
                self.monitor.resolve(invalid)
        self.assertEqual(self.monitor.estimate(a), original)
        self.monitor.resolve(mark)
        with self.assertRaises(ValueError):
            self.monitor.resolve(mark)
        calibrated = self.monitor.estimate(a)
        repeated = self.attempt("a")
        value = self.monitor.predict(repeated, torch.eye(2))
        self.assertEqual(self.monitor.resolve(self.book.resolve(repeated.ticket, 0)), 1.-value)
        self.assertEqual(self.monitor.estimate(a), calibrated)
        b = self.attempt("b")
        self.monitor.predict(b)
        self.monitor.clear_pending()
        with self.assertRaises(ValueError):
            self.monitor.resolve(self.book.resolve(b.ticket, 0))
        self.assertEqual(self.monitor.estimate(a), calibrated)

    def test_activity_and_prior_reasoning_are_learned_from_outcomes(self):
        aligned = torch.eye(3, requires_grad=True)
        stable = torch.tensor([.95, .05])
        for i in range(50):
            a = self.attempt(str(i))
            right = i % 2 == 0
            activity = (aligned if right else -aligned).clone()
            previous = stable.clone() if right else stable.flip(0)
            self.monitor.predict(a, activity, previous)
            with torch.no_grad():
                activity.zero_()
                previous.zero_()
            self.monitor.resolve(self.book.resolve(a.ticket, int(not right)))
        self.assertIsNone(aligned.grad)
        probe = self.attempt("probe")
        estimate = self.monitor.estimate
        self.assertGreater(estimate(probe, aligned), estimate(probe, -aligned) + .1)
        self.assertGreater(estimate(probe, previous=stable),
                           estimate(probe, previous=stable.flip(0)) + .1)
        with self.assertRaises(ValueError):
            self.monitor.resolve(self.book.resolve(probe.ticket, 0))

    def test_persistent_overconfidence_improves_on_distinct_probe_keys(self):
        # A deliberately miscalibrated model is right once in five at 80% confidence.
        for i in range(50):
            a = self.attempt(str(i))
            self.monitor.predict(a)
            self.monitor.resolve(self.book.resolve(a.ticket, int(i % 5 != 0)))
        probe = [self.attempt("new"+str(i)) for i in range(5)]
        def brier(estimate):
            return sum((estimate(a)-int(i == 0))**2 for i, a in enumerate(probe))/len(probe)
        self.assertLess(brier(self.monitor.estimate), brier(lambda a: a.confidence) / 2)

    def test_invalid_observations_cannot_lock_a_ticket(self):
        a = self.attempt("a")
        for bad in [torch.eye(1), torch.tensor([1., 1.]), torch.tensor([-.1, 1.1]),
                    torch.tensor([float("nan"), .1])]:
            with self.assertRaises(ValueError):
                self.monitor.predict(a, previous=bad)
        for bad in [torch.zeros(1), torch.zeros(1, 0), torch.tensor([[float("inf")]])]:
            with self.assertRaises(ValueError):
                self.monitor.predict(a, activity=bad)
        self.assertAlmostEqual(self.monitor.predict(a, torch.zeros(1, 2)), a.confidence)
