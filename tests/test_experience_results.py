import json
from pathlib import Path
import tempfile
import unittest

from serna.experience_results import summarize


def trial(seed, mode):
    gold = [seed, 1-seed]

    def exam(first, second, probability, guards):
        guesses = [gold[0] if first else gold[1], gold[1] if second else gold[0]]
        row = dict(guesses=guesses, correct=first+second, probability=probability,
                   nll=2-first-second, open_correct=int(first))
        perfect = dict(guesses=gold, correct=2, probability=[.8, .9], nll=.15, open_correct=0)
        return dict(recall=row, reword=perfect, application=row, retained=guards)

    base = exam(False, True, [.1, .8], [True, False])
    first = exam(False, True, [.3, .6], [True, False])
    last = exam(True, True, [.8, .9], [False, True])
    reset = exam(True, False, [.6, .3], [False, True]) if seed else base
    return dict(seed=seed, arm=mode, assignment=dict(zip(("Z", "A"), gold)),
                curve=[base, first, last], restart=reset, windows=[dict(isolated=bool(seed))],
                attempts=[dict(correct=b, raw=.8, confidence=.5, used=b)
                          for b in (True, False, True, False)])


class ExperienceResultsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Path(directory.name)
        self.write("plan", dict(seeds=[0, 1], modes=["immediate", "provisional"]))
        for mode in ("immediate", "provisional"):
            for seed in (0, 1):
                self.write(f"{seed}-{mode}", trial(seed, mode))

    def write(self, name, value):
        (self.store/(name+".json")).write_text(json.dumps(value), encoding="utf-8")

    def test_scores_learning_and_fresh_session_against_the_same_baseline(self):
        result = summarize(self.store)
        self.assertEqual(set(result["modes"]), {"immediate", "provisional"})
        row = result["modes"]["provisional"]
        self.assertEqual((row["examples"], row["attempts"], row["writes"]), (4, 8, 4))
        self.assertAlmostEqual(row["raw_brier"], .34)
        self.assertEqual(row["monitor_brier"], .25)
        self.assertEqual(row["baseline"]["recall"]["accuracy"], .5)
        self.assertAlmostEqual(row["after_first"]["recall"]["missed_probability_gain"], .2)
        self.assertEqual(row["after_second"]["application"]["nll_gain"], 1.)
        reset = row["restart"]
        self.assertEqual(reset["recall"]["recovered"], 1)
        self.assertEqual(reset["recall"]["lost"], 1)
        self.assertAlmostEqual(reset["recall"]["missed_probability_gain"], .25)
        self.assertEqual(reset["recall"]["open_accuracy"], .25)
        self.assertEqual(reset["retention"]["fraction"], .5)
        self.assertIsNone(reset["reword"]["missed_probability_gain"])
        self.assertFalse((self.store/"summary.json").exists())

    def test_unmatched_assignments_are_rejected(self):
        item = trial(1, "provisional")
        item["assignment"] = {"X": 1, "A": 0}
        self.write("1-provisional", item)
        with self.assertRaises(ValueError):
            summarize(self.store)
