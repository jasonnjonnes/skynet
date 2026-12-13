"""The English corpus requires no model, GPU, downloads or external data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from serna.language_school_sources import Corpus, _alias


class _Tokenizer:
    def token_to_id(self, token):
        return ("<pad>", "<bos>", "<eos>", "<unk>").index(token)

    def encode(self, text, add_special_tokens=False):
        # Preserve spaces and simulate a faulty boundary on one prompt.
        ids = [3 if c == "~" else ord(c) for c in text.replace("Unstable. ", "!")]
        return SimpleNamespace(ids=ids)


def _qa(family, group, i):
    answer = ("Eve", "Theo", "Ben", "Pia")[i]
    if family == "ropes":
        passage = ("Background: " + "Leaves can come in different colors. " * 8
                   + f"Hotter water evaporates more quickly. Situation: In {group}, {answer} heated water.")
        question = f"At whose station will water evaporate first, {answer} or Joy?"
    else:
        passage = f"At {group}, station {i} was run by {answer}."
        question = "Who ran the station?"
    return dict(family=family, group=group, passage=passage, question=question,
                answers=[answer, "The " + answer.upper()])


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tokenizer = _Tokenizer()
        train, held = [], []
        for family in ("squad", "ropes"):
            train.extend(_qa(family, "practice" + family, i) for i in range(4))
            for j in range(2):
                held.extend(_qa(family, f"held{family}{j}", i) for i in range(4))
        held.append(dict(train[0], group="leaked-copy"))
        held.append(dict(train[0], passage="Different paragraph from a practice article."))
        for split, rows in (("train", train), ("validation", held)):
            (self.root / (split + "-reading.jsonl")).write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
        (self.root / "train.txt").write_text(
            "Unstable. Should be excluded.\nUnknown ~. Also excluded.\n"
            "Mr. Green opened a door. The cat ran outside! An unfinished sentence\n", encoding="utf8")
        (self.root / "train-dialogue.txt").write_text(
            "User: Hi Assistant: Hello! User: Where is the cat? Assistant: Outside.\n", encoding="utf8")

    def corpus(self, limit=196):
        return Corpus(self.tokenizer, self.root, self.root, 319, limit)

    def test_indexed_access_is_independent_of_call_order(self):
        first, second = self.corpus(), self.corpus()
        for source in ("prose", "dialogue", "ropes", "squad"):
            a = [first.get(source, i) for i in range(6)]
            b = [second.get(source, i) for i in reversed(range(6))]
            self.assertEqual(a, list(reversed(b)))
            for prompt, tail, why in a:
                encode = self.tokenizer.encode
                self.assertLess(len(encode(prompt + tail + why).ids), first.limit)
                self.assertEqual(encode(prompt + tail).ids, encode(prompt).ids + encode(tail).ids)
                if source in ("squad", "ropes"):
                    self.assertTrue(prompt.endswith("\nAnswer:"))
                    self.assertTrue(tail.startswith(" "))
                    self.assertIn("practice", prompt)
        self.assertEqual(first.get("prose", 0), ("Mr. Green opened a door.", " The cat ran outside!", ""))
        self.assertEqual(first.get("dialogue", 0),
                         ("User: Where is the cat? Assistant:", " Outside.", ""))
        self.assertIn("Hotter water evaporates more quickly. Situation:", first.get("ropes", 0)[0])

    def test_no_question_group_or_passage_reuse(self):
        corpus = self.corpus()
        self.assertEqual(json.loads(json.dumps(corpus.counts))["heldout_groups"],
                         {"validation": 2, "test": 2})
        exams = [corpus.exam(split, 8) for split in ("validation", "test")]
        self.assertEqual(exams[0][:3], corpus.exam("validation", 3))
        self.assertEqual(exams[1], self.corpus().exam("test", 8))
        for panel in exams:
            self.assertEqual(len({l.passage for l in panel}), 8)
            self.assertEqual([l.topic for l in panel], ["squad", "ropes"] * 4)
            for lesson in panel:
                self.assertIn("held", lesson.passage)
                self.assertEqual(len(set(map(_alias, lesson.choices))), 4)
                self.assertIn(lesson.answer, lesson.choices)
                if lesson.topic == "ropes":
                    self.assertIn("Joy", lesson.choices)
                prompt = f"{lesson.passage}\nQuestion: {lesson.question}\nAnswer:"
                for choice in lesson.choices:
                    self.assertLessEqual(1 + len(prompt + " " + choice), corpus.limit)
        for family in ("squad", "ropes"):
            for j in range(2):
                group = f"held{family}{j}"
                self.assertEqual(sorted(sum(group in l.passage for l in panel) for panel in exams), [0, 4])

    def test_insufficient_or_invalid_requests_do_not_leak_examples(self):
        corpus = self.corpus()
        self.assertEqual(corpus.exam("test", 0), [])
        with self.assertRaises(ValueError):
            corpus.exam("train", 1)
        with self.assertRaises(ValueError):
            corpus.exam("validation", 9)
        with self.assertRaises(ValueError):
            corpus.get("test", 1)
        with self.assertRaises(ValueError):
            corpus.get("prose", -1)
        with self.assertRaises(ValueError):
            self.corpus(limit=8).get("squad", 0)
