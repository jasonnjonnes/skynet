"""Split integrity and causal boundaries of the short pathway lessons."""
from collections import Counter
from pathlib import Path
import random
import re
import unittest

from serna.pathway_lessons import lessons


SPLITS = ("train", "validation", "exam")


class PathwayLessonsTest(unittest.TestCase):
    def test_unique_subjects_and_text(self):
        subjects = set()
        material = set()
        for split,count in zip(SPLITS,(10,3,8),strict=True):
            rows = lessons(split)
            self.assertEqual(len(rows),count)
            for row in rows:
                self.assertNotIn(row.domain,subjects)
                subjects.add(row.domain)
                for text in [row.text,*(ex.prefix for pair in row.pairs for ex in pair)]:
                    normalized = " ".join(text.lower().split())
                    self.assertNotIn(normalized,material)
                    self.assertTrue(normalized)
                    material.add(normalized)
                    self.assertNotIn("?",text)
                    self.assertNotIn("\n",text)
                    self.assertEqual(text.strip(),text)
        with self.assertRaises(ValueError):
            lessons("all")

    def test_plumbing_is_reserved_for_the_exam(self):
        excluded = re.compile(r"\b(?:water|pump|hose|pipe|tap|valve|drain|tank|fluid|flow|"
                              r"liquid|leak|bath|plumb|inlet|pressure)\w*")
        for split in ("train","validation"):
            for row in lessons(split):
                texts = (row.domain,row.text,*(ex.prefix for pair in row.pairs for ex in pair))
                self.assertNotRegex(" ".join(texts).lower(),excluded)
        held_out = [row for row in lessons("exam") if row.domain.startswith("plumbing")]
        self.assertEqual(len(held_out),4)
        answers = Counter(ex.answer for row in held_out for pair in row.pairs for ex in pair)
        self.assertEqual(answers,{" on":6," off":6," up":6," down":6})

    def test_minimal_pairs_are_balanced_and_reproducible(self):
        state = random.getstate()
        for split in SPLITS:
            rows = lessons(split)
            self.assertEqual(rows,lessons(split))
            pairs = [pair for row in rows for pair in row.pairs]
            self.assertTrue(all(len(row.pairs)==3 for row in rows))
            positions = Counter(pair.first.answer in (" on"," up") for pair in pairs)
            self.assertLessEqual(abs(positions[True]-positions[False]),1)
            for first,second in pairs:
                self.assertIn({first.answer,second.answer},({" on"," off"},{" up"," down"}))
                self.assertNotEqual(first.prefix,second.prefix)
                # Check the public prefix alone cannot contain enumerated answers.
                for ex in (first,second):
                    self.assertNotRegex(ex.prefix.lower(),r"\b(?:on or off|up or down|answer|choice)\b")
        self.assertEqual(state,random.getstate())

    def test_single_token_answers_and_no_truncation_on_local_baseline(self):
        options = (Path("/mnt/d/Skynet-Training"),Path("D:/Skynet-Training"))
        files = [p/"serena-meta-base-20261212"/"tokenizer.json" for p in options]
        path = next((p for p in files if p.is_file()),None)
        if path is None:
            self.skipTest("Local Serena baseline tokenizer unavailable")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(path))
        def ids(text):
            return tokenizer.encode(text,add_special_tokens=False).ids
        for split in SPLITS:
            for lesson in lessons(split):
                self.assertLess(len(ids(lesson.text)),64)
                for pair in lesson.pairs:
                    for ex in pair:
                        answer = ids(ex.answer)
                        self.assertEqual(len(answer),1)
                        self.assertLess(answer[0],1024)
                        self.assertEqual(tokenizer.decode(answer),ex.answer)
                        prefix = ids(ex.prefix)
                        self.assertLess(len(prefix),64)
                        self.assertEqual(ids(ex.prefix+ex.answer),prefix+answer)
