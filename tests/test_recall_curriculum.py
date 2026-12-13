"""Check that supervision stays outside the incoming English conversation."""
import random
import re
import unittest

from serna.recall_curriculum import _event, _ownership, sample


class RecallCurriculumTests(unittest.TestCase):
    def test_distribution_and_separate_supervision(self):
        rng = random.Random(19684)
        repeat = random.Random(19684)
        general = 0
        lengths = set()
        for _ in range(2500):
            messages, answer = sample(rng)
            self.assertEqual((messages, answer), sample(repeat))
            self.assertIsInstance(messages, tuple)
            self.assertTrue(messages[-1].endswith("?"))
            if answer is None:
                general += 1
                continue
            words = re.findall(r"[a-zA-Z]+", " ".join(messages[:-1]))
            self.assertIn(answer, words)
            self.assertNotIn(answer, re.findall(r"[a-zA-Z]+", messages[-1]))
            lengths.add(len(messages))
        self.assertTrue(.12 < general / 2500 < .18)
        self.assertTrue({2, 3, 4}.issubset(lengths))

    def test_both_roles_in_both_voices(self):
        rng = random.Random(71)
        combinations = set()
        for _ in range(500):
            fact, question, answer = _event(rng)
            words = fact.strip(".").split()
            passive = " by " in fact
            actor, receiver = (words[-1], words[0]) if passive else (words[0], words[-1])
            asking_receiver = question.startswith("Who did ") or " was " + words[2 if passive else 1] in question
            self.assertEqual(answer, receiver if asking_receiver else actor)
            combinations.add((passive, asking_receiver))
        self.assertEqual(len(combinations), 4)

    def test_ownership_looks_up_distinct_objects_and_missing_items(self):
        rng = random.Random(817)
        positions = set()
        for i in range(400):
            fact, question, answer = _ownership(rng, missing=i % 3 == 0)
            objects = re.findall(r"[Tt]he (\w+)", fact)
            self.assertEqual(len(set(objects)), len(objects))
            names = re.findall(r"\b(?!The\b)[A-Z][a-z]+", fact)
            self.assertEqual(len(set(names)), len(objects))
            mentioned = [j for j, obj in enumerate(objects) if obj in question.strip("?").split()]
            if i % 3 == 0:
                self.assertEqual(mentioned, [])
                self.assertIsNone(answer)
            else:
                self.assertEqual(mentioned, [names.index(answer)])
                positions.add(mentioned[0])
        self.assertEqual(positions, {0, 1, 2})
