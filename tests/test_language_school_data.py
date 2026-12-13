"""Check the generated English curriculum without loading a model."""
from collections import Counter, defaultdict
from itertools import combinations, permutations
import random
import re
import unittest

from serna.language_school_data import Lesson, lessons


class LanguageSchoolDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = [lessons(split, 73, 1800) for split in ("train", "validation", "test")]

    def test_repeatable_prefix_and_inputs(self):
        state = random.getstate()
        self.assertEqual(lessons("train", 73, 80), self.splits[0][:80])
        self.assertNotEqual(lessons("train", 74, 80), self.splits[0][:80])
        self.assertEqual(lessons("test", 73, 0), [])
        self.assertEqual(random.getstate(), state)
        for args in (("dev", 73, 2), ("test", 73, -1), ("train", 73, 0.5)):
            with self.assertRaises(ValueError):
                lessons(*args)

    def test_unique_balanced_and_compact(self):
        topics = {"negation", "quantity", "spatial", "transfer", "dialogue",
                  "temporal", "synonyms", "pronoun", "science"}
        for rows in self.splits:
            self.assertEqual(len({(x.passage, x.question) for x in rows}), len(rows))
            self.assertEqual(Counter(x.topic for x in rows), dict.fromkeys(topics, 200))
            positions = defaultdict(Counter)
            for x in rows:
                self.assertIsInstance(x, Lesson)
                self.assertTrue(x.question.endswith("?"))
                self.assertIn(x.answer, x.explanation)
                self.assertEqual(len(x.choices), 4)
                self.assertEqual(len(set(x.choices)), 4)
                self.assertTrue(set(x.choices).issubset(re.findall(r"\w+", x.passage)))
                positions[x.topic][x.choices.index(x.answer)] += 1
                self.assertLessEqual(len((x.passage + x.question + x.answer).encode()), 230)
            for counts in positions.values():
                self.assertEqual(set(counts), {0, 1, 2, 3})
                self.assertLess(max(counts.values()), 80)

    def test_split_entities_and_templates_are_held_out(self):
        entities = [{choice for x in rows for choice in x.choices} for rows in self.splits]
        pattern = re.compile(r"\b(?:" + "|".join(sorted(set.union(*entities))) + r"|\d+)\b")
        for i, j in combinations(range(3), 2):
            self.assertTrue(entities[i].isdisjoint(entities[j]))
            for field in ("passage", "question"):
                a, b = [{pattern.sub("_", getattr(x, field)) for x in rows}
                        for rows in (self.splits[i], self.splits[j])]
                self.assertTrue(a.isdisjoint(b))

    def test_spatial_facts_have_one_solution(self):
        for rows in self.splits:
            for x in rows:
                if x.topic != "spatial":
                    continue
                facts = re.findall(r"The (\w+) [^.]+ (left|right) of the (\w+)", x.passage)
                valid = [p for p in permutations(x.choices)
                         if all((p.index(a) < p.index(b)) == (side == "left")
                                for a, side, b in facts)]
                self.assertEqual(len(valid), 1)
                order = valid[0] if "left" in x.question else valid[0][::-1]
                self.assertEqual(x.answer, order[int("second" in x.question)])

    def test_quantities_require_the_final_count(self):
        for rows in self.splits:
            changed = 0
            for x in rows:
                if x.topic != "quantity":
                    continue
                counts = {name: int(n) for name, n in
                          re.findall(r"(\w+) (?:had|(?:started )?with) (\d+)", x.passage)}
                self.assertEqual(set(counts), set(x.choices))
                best = max if "most" in x.question else min
                changed += x.answer != best(counts, key=counts.get)
                a, n, b = re.search(r"(\w+) gave (\d+) to (\w+)", x.passage).groups()
                counts[a] -= int(n)
                counts[b] += int(n)
                self.assertGreaterEqual(min(counts.values()), 0)
                self.assertEqual(len(set(counts.values())), 4)
                self.assertEqual(x.answer, best(counts, key=counts.get))
            self.assertGreater(changed, 30)

    def test_science_uses_each_samples_own_limit(self):
        for rows in self.splits:
            for x in rows:
                if x.topic != "science":
                    continue
                samples = re.findall(r"(\w+)'s reached (\d+) C \(limit (\d+) C\)", x.passage)
                self.assertEqual(len(samples), 4)
                matching = [name for name, reading, limit in samples
                            if (int(reading) > int(limit)) == ("melted" in x.question)]
                self.assertEqual(matching, [x.answer])
