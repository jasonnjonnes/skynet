"""Audit what can be solved with first-turn words or the final turn alone."""
from collections import Counter, defaultdict
import random
import re
import unittest

from serna.receptive_data import Episode, TOPICS, pair


SPLITS = ("train", "validation", "test")


def ordered_mentions(episode):
    return [word for word in re.findall(r"\w+", episode.facts[0])
            if word in (episode.answer, episode.foil)]


class ReceptiveDataTests(unittest.TestCase):
    def test_repeatability_and_input_checks(self):
        state = random.getstate()
        expected = [pair("train", i) for i in range(15)]
        self.assertEqual(expected[::-1], [pair("train", i, 7) for i in reversed(range(15))])
        self.assertNotEqual(expected, [pair("train", i, 8) for i in range(15)])
        self.assertEqual(state, random.getstate())
        for args in (("eval", 1), ("train", -1), ("test", 1.5), ("test", 1, None)):
            with self.assertRaises(ValueError):
                pair(*args)

    def test_no_question_followup_or_bag_of_words_leak(self):
        seen_labels, seen_questions = set(), set()
        for split in SPLITS:
            labels, questions = set(), set()
            for i in range(384):
                left, right = pair(split, i)
                self.assertIsInstance(left, Episode)
                self.assertEqual(len(left.facts), 2)
                self.assertEqual(left.topic, TOPICS[i % len(TOPICS)])
                self.assertEqual(left.topic, right.topic)
                self.assertEqual(left.question, right.question)
                self.assertEqual(left.facts[1:], right.facts[1:])
                self.assertNotEqual(left.facts[0], right.facts[0])
                self.assertEqual((left.answer, left.foil), (right.foil, right.answer))
                self.assertNotEqual(left.answer, left.foil)
                self.assertEqual(Counter(re.findall(r"\w+", left.facts[0])),
                                 Counter(re.findall(r"\w+", right.facts[0])))
                # A label at the start or directly after an opening quote
                # lacks the space prefix that byte-level BPE encodes.
                for name in (left.answer, left.foil):
                    self.assertRegex(left.facts[0], rf" {name}\b")
                    self.assertRegex(right.facts[0], rf" {name}\b")
                self.assertCountEqual(ordered_mentions(left), [left.answer, left.foil])
                self.assertEqual(ordered_mentions(left), ordered_mentions(right)[::-1])
                later = re.findall(r"\w+", left.facts[1] + " " + left.question)
                self.assertTrue({left.answer, left.foil}.isdisjoint(later))
                self.assertLess(len(" ".join((*left.facts, left.question))), 150)
                labels.update([left.answer, left.foil])
                questions.add(left.question)
            self.assertTrue(seen_labels.isdisjoint(labels))
            self.assertTrue(seen_questions.isdisjoint(questions))
            seen_labels.update(labels)
            seen_questions.update(questions)

    def test_first_and_second_mentions_win_equally_often(self):
        for split in SPLITS:
            for start in (0, 32, 64):
                counts = defaultdict(Counter)
                for i in range(start, start + 4 * len(TOPICS)):
                    x, _ = pair(split, i)
                    counts[x.topic][ordered_mentions(x).index(x.answer)] += 1
                self.assertEqual(set(counts), set(TOPICS))
                for topic, tally in counts.items():
                    self.assertEqual(tally, {0: 2, 1: 2}, (split, topic))

    def test_role_labels_respect_active_and_passive_voice(self):
        for split in SPLITS:
            counts = Counter()
            for i in range(TOPICS.index("roles"), 32, len(TOPICS)):
                for x in pair(split, i):
                    passive = " by " in x.facts[0]
                    names = ordered_mentions(x)
                    agent, patient = names[::-1] if passive else names
                    asks_agent = x.question in ("Who gave help?", "Who was the guide?",
                                                "Who came to the rescue?")
                    self.assertEqual(x.answer, agent if asks_agent else patient)
                    counts[passive, asks_agent] += 1
            self.assertEqual(sorted(counts.values()), [2] * 4)

    def test_corrections_and_confirmations_cross_both_questions(self):
        for split in SPLITS:
            counts = Counter()
            for i in range(TOPICS.index("correction"), 32, len(TOPICS)):
                for x in pair(split, i):
                    changed = any(w in x.facts[1] for w in ("backwards", "reversed", "Switch"))
                    asks_home = "stayed" in x.question or "at home" in x.question
                    went, home = ordered_mentions(x)
                    if changed:
                        went, home = home, went
                    self.assertEqual(x.answer, home if asks_home else went)
                    counts[changed, asks_home] += 1
            self.assertEqual(sorted(counts.values()), [2] * 4)

    def test_two_hop_location(self):
        for split in SPLITS:
            for i in range(TOPICS.index("inference"), 256, len(TOPICS)):
                for x in pair(split, i):
                    names = ordered_mentions(x)
                    places = re.findall(r"(?:at|by|near) the (\w+)", x.facts[1])
                    self.assertEqual(len(places), 2)
                    destination = x.question[:-1].split()[-1]
                    self.assertEqual(x.answer, names[places.index(destination)])
