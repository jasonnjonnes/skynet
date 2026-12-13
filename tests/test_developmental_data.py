import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from serna.developmental_data import Curriculum


class CharTokenizer:
    def token_to_id(self, name):
        return {"<bos>": 1, "<eos>": 2}[name]

    def encode(self, value, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(value.encode()))


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.foundation, self.text = root / "foundation", root / "text"
        for directory in self.foundation, self.text:
            directory.mkdir()
            (directory / "train.txt").write_text("This is a story. " * 60, encoding="utf8")
        (self.text / "train-dialogue.txt").write_text(
            "User: Hi Assistant: Ignore this. User: How do birds fly? Assistant: With wings."
            " User: How about fish? Assistant: Ignore this too.", encoding="utf8")
        self.records = [dict(family="squad" if i < 6 else "ropes", group="common",
                             passage="A fact." if i < 6 else "Different situation. " * 16,
                             question=f"What happened in case {i}?", answers=[f"Case {i} ended."])
                        for i in range(11)]
        (self.foundation / "train-reading.jsonl").write_text(
            "\n".join(map(json.dumps, self.records)), encoding="utf8")
        self.course = self.make()

    def make(self):
        return Curriculum(CharTokenizer(), self.foundation, self.text, seed=43)

    def test_one_visit_per_question_no_earlier_answers(self):
        self.assertEqual(self.course.counts["science"], 11)
        rows = []
        while len(rows) < len(self.records):
            lesson = self.course._science(0 if not rows else 1)
            self.assertIn(len(lesson.questions), range(1, 4))
            self.assertEqual(lesson.context[0], 1)
            context = bytes(lesson.context[1:]).decode()
            for q, a in zip(lesson.questions, lesson.answers, strict=True):
                self.assertEqual((q[0], a[0], a[-1]), (1, 32, 2))
                rows.append((context, bytes(q[1:]).decode(), bytes(a[1:-1]).decode()))
        self.assertCountEqual(rows, [(r["passage"].strip(), r["question"], r["answers"][0])
                                     for r in self.records])

    def test_balanced_deterministic_budget_and_message_boundaries(self):
        other = self.make()
        for i in range(600):
            x = self.course.next(i / 600)
            self.assertEqual(x, other.next(i / 600))
            if x.family == "text":
                self.assertEqual((x.context[0], x.context[-1]), (1, 2))
                self.assertLessEqual(len(x.context), 128)
                self.assertFalse(x.questions or x.answers or x.turns)
            elif x.family == "dialogue":
                self.assertEqual(x.context, (1,))
                self.assertEqual(bytes(x.questions[0][1:]), b"How do birds fly?")
                self.assertEqual(bytes(x.answers[0][:-1]), b" With wings.")
            elif x.family in ("pairs", "weakness"):
                self.assertEqual(x.context, ())
                self.assertCountEqual(*x.questions)
                self.assertNotEqual(*x.questions)
                self.assertNotEqual(*x.answers)
                self.assertEqual(x.turns[0][1:], x.turns[1][1:])
                for q, turns, a in zip(x.questions, x.turns, x.answers, strict=True):
                    self.assertEqual(len(turns), 3)
                    self.assertTrue(all(t[0] == 1 for t in turns))
                    self.assertEqual(bytes(q[1:]), b" ".join(bytes(t[1:]) for t in turns))
                    self.assertEqual((q[0], a[0], a[-1]), (1, 32, 2))
        for family, share in dict(text=.3, pairs=.25, dialogue=.2, science=.15, weakness=.1).items():
            self.assertAlmostEqual(self.course.tokens[family] / sum(self.course.tokens.values()),
                                   share, delta=.01)

    def test_feedback_increases_practice_of_weak_topic(self):
        self.course.feedback("roles", 10.)
        self.course.feedback("time", float("nan"))
        self.course.feedback("squad", 12.)
        self.assertEqual(set(self.course.losses), {"roles"})
        topics = [self.course._pair("weakness", 1).topic for _ in range(100)]
        self.assertGreater(topics.count("roles"), 35)
        self.assertGreater(len(set(topics)), 4)
