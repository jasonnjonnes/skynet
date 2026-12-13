"""Panel integrity checks independent of model behavior."""
from collections import Counter, defaultdict
import random
import re
import unittest

from serna import receptive_data
from serna.relation_holdout import TOPICS, pair


SPLITS = ("validation", "test")


def mentions(episode):
    return [word for word in episode.facts[0].split()
            if word in {episode.answer, episode.foil}]


class RelationHoldoutTests(unittest.TestCase):
    def test_repeatability_and_no_training_interface(self):
        state = random.getstate()
        for split in SPLITS:
            rows = [pair(split, i) for i in range(32)]
            self.assertEqual(rows[::-1], [pair(split, i, 7) for i in reversed(range(32))])
            self.assertNotEqual(rows, [pair(split, i, 9) for i in range(32)])
        self.assertEqual(state, random.getstate())
        for args in (("train", 0), ("test", -1), ("test", False),
                     ("validation", 0.1), ("test", 0, True)):
            with self.assertRaises(ValueError):
                pair(*args)

    def test_adjacent_questions_share_both_worlds_and_reverse_answers(self):
        for split in SPLITS:
            for seed in (7, 13903, 153):
                unique = set()
                for k in range(16):
                    rows, other = pair(split, 2*k, seed), pair(split, 2*k+1, seed)
                    self.assertNotEqual(rows[0].question, other[0].question)
                    for left, right in zip(rows, other):
                        self.assertEqual(left.facts, right.facts)
                        self.assertEqual((left.answer, left.foil), (right.foil, right.answer))
                    for a, b in (rows, other):
                        self.assertEqual(a.topic, b.topic)
                        self.assertEqual(a.question, b.question)
                        self.assertEqual(a.facts[1:], b.facts[1:])
                        self.assertEqual((a.answer, a.foil), (b.foil, b.answer))
                        self.assertNotEqual(a.facts[0], b.facts[0])
                        self.assertCountEqual(a.facts[0].split(), b.facts[0].split())
                        self.assertEqual(mentions(a), mentions(b)[::-1])
                        self.assertCountEqual(mentions(a), [a.answer, a.foil])
                        self.assertNotEqual(a.answer, a.foil)
                        later = re.findall(r"\w+", a.question + " " + a.facts[1])
                        self.assertTrue({a.answer, a.foil}.isdisjoint(later))
                        unique.update((e.facts, e.question) for e in (a, b))
                self.assertEqual(len(unique), 64)

    def test_disjoint_names_and_phrasing(self):
        names = set(" ".join(receptive_data._NAMES).split())
        questions, asides = set(), set()
        for split in ("train", "validation", "test"):
            for i in range(384):
                row, _ = receptive_data.pair(split, i)
                questions.add(row.question)
                asides.add(row.facts[1])
        for split in SPLITS:
            rows = [row for i in range(32) for row in pair(split, i)]
            for seen, fresh in ((names, {e.answer for e in rows}),
                                (questions, {e.question for e in rows}),
                                (asides, {e.facts[1] for e in rows})):
                self.assertTrue(seen.isdisjoint(fresh))
                seen.update(fresh)

    def test_labels_and_counterbalances(self):
        for split in SPLITS:
            for start in (0, 32, 64):
                position = defaultdict(Counter)
                name_counts = defaultdict(Counter)
                by_question = defaultdict(Counter)
                for i in range(start, start + 32):
                    row, _ = pair(split, i)
                    position[row.topic][mentions(row).index(row.answer)] += 1
                    name_counts[row.topic][row.answer] += 1
                    if row.topic in ("active", "passive"):
                        agent, patient = mentions(row)
                        if " by " in row.facts[0]:
                            agent, patient = patient, agent
                        ask_agent = row.question in (
                            "Who did the following?", "Who made the call?",
                            "Who gave the hug?", "Who said thanks?")
                        self.assertEqual(row.answer, agent if ask_agent else patient)
                    else:
                        objects = re.findall(
                            r"\b(?:sled|bike|rabbit|fish|cat|dog|truck|boat)\b", row.facts[0])
                        self.assertEqual(len(objects), 2)
                        requested = next(x for x in objects if x in row.question)
                        self.assertEqual(row.answer, mentions(row)[objects.index(requested)])
                    by_question[row.question][mentions(row).index(row.answer)] += 1
                self.assertEqual(set(position), set(TOPICS))
                for topic in TOPICS:
                    self.assertEqual(position[topic], {0: 4, 1: 4})
                    self.assertEqual(sorted(name_counts[topic].values()), [2]*4)
                for counts in by_question.values():
                    self.assertEqual(counts[0], counts[1])
