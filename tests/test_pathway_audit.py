"""Isolation and shortcut controls for the second text audit."""
from collections import Counter
from pathlib import Path
import re
import unittest

from serna.pathway_audit import lessons
from serna.pathway_lessons import Lesson, lessons as original


def _phrases(text):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 4]) for i in range(len(words) - 3)}


class PathwayAuditTest(unittest.TestCase):
    def test_fresh_subjects_and_wording(self):
        prior = [row for split in ("train", "validation", "exam") for row in original(split)]
        subjects = {row.domain for row in prior}
        text = {row.text for row in prior}
        prompts = {ex.prefix for row in prior for pair in row.pairs for ex in pair}
        phrases = set().union(*(_phrases(p) for p in prompts))
        self.assertEqual(lessons(), lessons())
        self.assertEqual(len(lessons()), 8)
        for row in lessons():
            self.assertIsInstance(row, Lesson)
            self.assertNotIn(row.domain, subjects)
            self.assertNotIn(row.text, text)
            subjects.add(row.domain)
            text.add(row.text)
            for pair in row.pairs:
                for ex in pair:
                    self.assertNotIn(ex.prefix, prompts)
                    self.assertFalse(_phrases(ex.prefix) & phrases)
                    prompts.add(ex.prefix)
                    self.assertNotIn(row.domain, ex.prefix.lower())
                    self.assertNotRegex(ex.prefix.lower(), r"\b(on|off|up|down|answer|choice)\b")

    def test_word_order_only(self):
        for row in lessons():
            self.assertEqual(len(row.pairs), 3)
            for a, b in row.pairs:
                self.assertIn({a.answer, b.answer}, ({" on", " off"}, {" up", " down"}))
                left, right = (re.findall(r"\w+|[^\w\s]", ex.prefix) for ex in (a, b))
                self.assertEqual(Counter(left), Counter(right))
                self.assertEqual(sum(x != y for x, y in zip(left, right, strict=True)), 2)
                self.assertEqual(a.prefix.rsplit(". ", 1)[1], b.prefix.rsplit(". ", 1)[1])

    def test_answer_order_balanced_in_each_panel(self):
        for plumbing in (False, True):
            rows = [row for row in lessons() if row.domain.startswith("plumbing") == plumbing]
            self.assertEqual(len(rows), 4)
            for position in (0, 1):
                counts = Counter(pair[position].answer for row in rows for pair in row.pairs)
                self.assertEqual(counts, {" on": 3, " off": 3, " up": 3, " down": 3})

    def test_local_tokenizer(self):
        roots = (Path("/mnt/d/Skynet-Training"), Path("D:/Skynet-Training"))
        files = (p / "serena-meta-base-20261212" / "tokenizer.json" for p in roots)
        path = next((p for p in files if p.is_file()), None)
        if path is None:
            self.skipTest("Local Serena baseline tokenizer unavailable")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(path))

        def ids(text):
            return tokenizer.encode(text, add_special_tokens=False).ids

        for row in lessons():
            self.assertLess(len(ids(row.text)), 64)
            for pair in row.pairs:
                self.assertEqual(Counter(ids(pair.first.prefix)), Counter(ids(pair.second.prefix)))
                for ex in pair:
                    answer = ids(ex.answer)
                    self.assertEqual(len(answer), 1)
                    self.assertEqual(tokenizer.decode(answer), ex.answer)
                    prefix = ids(ex.prefix)
                    self.assertLess(len(prefix), 64)
                    self.assertEqual(ids(ex.prefix + ex.answer), prefix + answer)
