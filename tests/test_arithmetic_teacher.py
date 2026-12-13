from dataclasses import fields, replace
from itertools import product
import unittest

from serna.arithmetic_teacher import Question, grade, lesson_split, verify


class ArithmeticTeacherTests(unittest.TestCase):
    def test_question_contains_only_requested_operands_and_operation(self):
        q = Question("*", 4, 4)
        self.assertEqual([f.name for f in fields(q)], ["op", "a", "b"])
        self.assertEqual((q.prompt, q.key), ("What is 4 times 4?", "4*4"))
        self.assertEqual(Question("+", 8, 4).prompt, "What is 8 plus 4?")
        self.assertNotEqual(Question("*", 3, 5).key, Question("*", 5, 3).key)
        with self.assertRaises(TypeError):
            grade(q, None)
        with self.assertRaises(TypeError):
            grade(q, True)
        for args in (("-", 4, 2), ("+", 1, -2), ("*", False, 5), ("+", 2.0, 3)):
            with self.assertRaises((ValueError, TypeError)):
                Question(*args)

    def test_delayed_correction_and_independent_verification(self):
        q = Question("*", 4, 4)
        report = grade(q, 12)
        self.assertFalse(report.correct)
        self.assertEqual(report.answer, 16)
        self.assertIn("4, 8, 12, 16", report.explanation)
        self.assertEqual(report.steps, tuple((Question("+", i, 4), i+4) for i in (0, 4, 8, 12)))
        self.assertTrue(verify(q, 12, report))
        self.assertFalse(verify(q, 16, report))
        # A correct final answer cannot excuse a missing, reordered or unrelated step.
        for bad in (replace(report, answer=15), replace(report, correct=True),
                    replace(report, explanation="4, 7, 12, 16"),
                    replace(report, steps=report.steps[1:]),
                    replace(report, steps=report.steps[::-1]),
                    replace(report, steps=((Question("+", 1, 3), 4), *report.steps[1:])),
                    replace(report, steps=((Question("+", 0, 4), 5), *report.steps[1:]))):
            self.assertFalse(verify(q, 12, bad))

    def test_all_small_values_including_zero_and_one(self):
        for a, b in product(range(10), repeat=2):
            for op, expected in (("+", a+b), ("*", a*b)):
                q = Question(op, a, b)
                report = grade(q, expected)
                self.assertTrue(report.correct)
                self.assertEqual(report.answer, expected)
                self.assertFalse(grade(q, -1).correct)
                self.assertEqual(len(report.steps), a if op == "*" else 0)
                for subproblem, result in report.steps:
                    self.assertEqual(subproblem.op, "+")
                    self.assertTrue(grade(subproblem, result).correct)

    def test_disjoint_partitions_include_no_worked_holdout_prefix(self):
        self.assertEqual(lesson_split(), lesson_split())
        for seed in (7, 19, 41, 7291):
            basic = lesson_split(seed)
            split = lesson_split(seed, both_orders=True)
            parts = (split.train, split.validation, split.test)
            index = {}
            for i, (part, canonical, count) in enumerate(zip(
                    parts, (basic.train, basic.validation, basic.test), (24, 6, 6), strict=True)):
                self.assertEqual(len(canonical), count)
                self.assertEqual(set(part), set(canonical) | {Question("*", q.b, q.a) for q in canonical})
                for q in part:
                    self.assertNotIn((q.a, q.b), index)
                    index[q.a, q.b] = i
            self.assertEqual(set(index), set(product(range(2, 10), repeat=2)))
            self.assertEqual(index[4, 4], 0)
            for (a, b), i in index.items():
                self.assertEqual(index[b, a], i)
                for k in range(2, a):
                    self.assertLessEqual(index[k, b], i)
            canaries = {frozenset((q.a, q.b)) for q in split.canaries}
            self.assertTrue(canaries and all(q.op == "+" for q in split.canaries))
            for part in parts:
                for q in part:
                    for add, _ in grade(q, 0).steps:
                        self.assertNotIn(frozenset((add.a, add.b)), canaries)
