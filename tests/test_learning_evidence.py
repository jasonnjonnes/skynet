"""Delayed predictions, externally checked corrections and per-domain calibration."""
from dataclasses import replace
import math
import unittest

import torch

from serna.arithmetic_teacher import Question, grade, verify
from serna.learning_evidence import GradeBook


def confident(answer):
    # Exact point mass after softmax, including zero-probability alternatives.
    logits = torch.full((32,), -10000., dtype=torch.float64)
    logits[answer] = 0.
    return logits


class LearningEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.questions = {}

        def checker(attempt, feedback):
            question = self.questions[(attempt.domain, attempt.key)]
            if verify(question, attempt.answer, feedback):
                return feedback.answer, "arithmetic_teacher"
            return None

        self.book = GradeBook(checker)

    def predict(self, q, logits):
        self.questions[q.op, q.key] = q
        return self.book.predict(q.op, q.key, logits)

    def test_feedback_can_arrive_out_of_order_and_uses_original_distribution(self):
        a, b = Question("+", 1, 1), Question("*", 4, 4)
        p = [.1, .6, .3]
        logits = torch.tensor(p, dtype=torch.float64).log().requires_grad_()
        first = self.predict(a, logits)
        second = self.predict(b, confident(16))
        with torch.no_grad():
            logits.copy_(torch.tensor([-10., -10., 10.]))
        self.assertEqual(first.answer, 1)
        self.assertAlmostEqual(first.confidence, .6, places=12)
        self.assertAlmostEqual(first.margin, .3, places=12)
        self.assertAlmostEqual(first.entropy, -sum(x*math.log(x) for x in p)/math.log(3), places=12)
        self.assertTrue(first.seek_feedback)
        self.assertEqual(first.reliability, .5)
        mark = self.book.resolve(second.ticket, grade(b, second.answer))
        self.assertIs(mark.attempt, second)
        self.assertTrue(mark.correct)
        self.assertEqual((mark.surprise, mark.error), (0., 0.))
        delayed = self.book.resolve(first.ticket, grade(a, first.answer))
        self.assertIs(delayed.attempt, first)
        self.assertEqual((delayed.target, delayed.correct, delayed.source), (2, False, "arithmetic_teacher"))
        self.assertAlmostEqual(delayed.surprise, .7)
        self.assertAlmostEqual(delayed.error, -.6)
        self.assertFalse(self.book.pending)
        self.assertIsNone(logits.grad)

    def test_reliability_is_specific_to_problem_domain_and_confidence_bin(self):
        for q, answer, reliability in ((Question("*", 2, 4), 8, .5),
                                        (Question("*", 2, 4), 8, 2/3),
                                        (Question("*", 3, 4), 12, 2/3)):
            attempt = self.predict(q, confident(answer))
            self.assertEqual(attempt.reliability, reliability)
            self.assertTrue(attempt.seek_feedback)
            self.book.resolve(attempt.ticket, grade(q, attempt.answer))
        q = Question("*", 4, 4)
        uncertain = self.predict(q, torch.zeros(32))
        self.assertEqual((uncertain.confidence, uncertain.margin, uncertain.reliability), (1/32, 0., .5))
        self.assertAlmostEqual(uncertain.entropy, 1.)
        self.assertTrue(uncertain.seek_feedback)
        other = self.predict(Question("+", 4, 4), confident(8))
        self.assertEqual(other.reliability, .5)
        self.assertTrue(other.seek_feedback)
        wrong = self.predict(q, confident(15))
        self.assertEqual((wrong.confidence, wrong.margin, wrong.entropy), (1., 1., 0.))
        self.assertEqual(wrong.reliability, .75)
        self.assertFalse(wrong.seek_feedback)
        # High confidence cannot override an independently checked correction.
        mark = self.book.resolve(wrong.ticket, grade(q, wrong.answer))
        self.assertEqual((mark.correct, mark.target, mark.surprise, mark.error), (False, 16, 1., -1.))
        next_attempt = self.predict(Question("*", 5, 4), confident(20))
        self.assertEqual(next_attempt.reliability, 3/5)
        self.assertTrue(next_attempt.seek_feedback)

    def test_bad_explanations_self_grading_and_ticket_replays_are_rejected(self):
        q = Question("*", 4, 4)
        attempt = self.predict(q, confident(12))
        correction = grade(q, attempt.answer)
        for invalid in (attempt.answer, attempt, replace(correction, correct=True),
                        replace(correction, explanation="Trust me."),
                        replace(correction, steps=correction.steps[:-1]),
                        grade(Question("*", 2, 8), attempt.answer)):
            with self.assertRaises(ValueError):
                self.book.resolve(attempt.ticket, invalid)
            self.assertIn(attempt.ticket, self.book.pending)
        self.assertEqual(self.predict(q, confident(12)).reliability, .5)
        mark = self.book.resolve(attempt.ticket, correction)
        with self.assertRaises((KeyError, ValueError)):
            self.book.resolve(attempt.ticket, correction)
        with self.assertRaises(ValueError):
            self.book.consume(replace(mark))
        self.book.consume(mark)
        with self.assertRaises(ValueError):
            self.book.consume(mark)
        self.assertEqual(self.predict(q, confident(16)).reliability, 1/3)

    def test_invalid_scores_and_out_of_range_grades_do_not_close_ticket(self):
        book = GradeBook(lambda _, feedback: feedback)
        for logits in (torch.ones(1), torch.ones(1, 2), torch.arange(3),
                       torch.tensor([1., float("nan")]), torch.tensor([float("inf"), 0.])):
            with self.assertRaises(ValueError):
                book.predict("math", "question", logits)
        self.assertFalse(book.pending)
        attempt = book.predict("math", "question", torch.tensor([0., 1.]))
        for bad in ((-1, "checker"), (2, "checker"), (True, "checker"), (0, ""), None):
            with self.assertRaises(ValueError):
                book.resolve(attempt.ticket, bad)
        mark = book.resolve(attempt.ticket, (1, "checker"))
        self.assertTrue(mark.correct)
        self.assertAlmostEqual(mark.error, 1. - attempt.confidence)
