"""Sanity checks on the symbolic benchmark, independent from neural predictions."""
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from serna.grounded_dictionary import Dictionary, Lookup, compare, run, trial
from serna.grounded_world import course


class DictionaryTests(unittest.TestCase):
    def test_learn_any_order_without_role_hints(self):
        for order in permutations(range(3)):
            model, lookup = Dictionary(), Lookup()
            for token, name in enumerate((12, 4, 20, 3, 32, 11)):
                # All singleton values are supplied via the same channel.
                model.observe((token, -1, -1), (name, -1, -1))
            self.assertIsNone(model.predict((0, 1, 2)))
            self.assertEqual(len(model.orders), 6)
            seen = tuple((12, 4, 20)[j] for j in order)
            model.observe((0, 1, 2), seen)
            lookup.observe((0, 1, 2), seen)
            self.assertEqual(model.orders, (order,))
            self.assertEqual(model.predict((3, 4, 5)), tuple((3, 32, 11)[j] for j in order))
            self.assertIsNone(model.predict((3, 4, 55)))
            self.assertEqual(lookup.predict((0, 1, 2)), seen)
            self.assertIsNone(lookup.predict((3, 4, 5)))

    def test_wait_for_disambiguating_experience(self):
        model = Dictionary()
        model.observe((23, -1, -1), (7, -1, -1))
        model.observe((99, -1, -1), (-1, 7, -1))
        model.observe((75, -1, -1), (8, -1, -1))
        model.observe((23, 99, 75), (7, 7, 8))
        self.assertEqual(len(model.orders), 2)
        self.assertIsNone(model.predict((75, 99, 23)))
        model.observe((75, 99, 23), (8, 7, 7))
        self.assertEqual(model.predict((75, 99, 23)), (8, 7, 7))

    def test_reversals_and_labels_do_not_affect_order_inference(self):
        exam = course(226, 0)
        steps = [0,100,200]
        scores, diag = trial(exam, steps)
        self.assertEqual(diag["orders_remaining"], [6,6,1])
        for key in ("command","pair"):
            self.assertEqual([s[key] for s in scores["dictionary"]], [0,0,1])
            self.assertEqual([s[key] for s in scores["lookup"]], [0,0,0])
        self.assertEqual([s["abstain"] for s in scores["dictionary"]], [1,1,0])
        self.assertEqual([s["vocab"] for s in scores["dictionary"]], [0,1,1])
        changed = replace(exam.commands, event=exam.commands.event.flip(1))
        altered, altered_diag = trial(replace(exam, commands=changed), steps)
        self.assertEqual(altered_diag, diag)
        self.assertEqual(altered["dictionary"][-1]["command"], 0)
        self.assertEqual(altered["dictionary"][-1]["abstain"], 0)

    def test_never_consult_later_observations(self):
        exam = course(222, 0)
        y = exam.study.event.clone()
        y[100:] = y[100:].flip(1)
        changed = replace(exam,study=replace(exam.study,event=y))
        self.assertEqual(trial(changed, [0, 12, 100]), trial(exam, [0, 12, 100]))

    def test_only_adds_new_standalone_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = json.dumps(dict(seeds=[111, 182], budgets=[0,100,200]))
            (root / "plan.json").write_text(plan)
            run(root)
            answer = json.loads((root / "dictionary.json").read_text())
            self.assertEqual(answer["arms"]["dictionary"]["first"]["pair"]["mean"], [0,0,1])
            with self.assertRaises(FileExistsError):
                run(root)
            self.assertEqual(sorted(f.name for f in root.iterdir()), ["dictionary.json","plan.json"])
            self.assertEqual((root / "plan.json").read_text(), plan)
            (root / "plan.json").write_text(json.dumps(dict(seeds=[1], budgets=[0,801])))
            with self.assertRaises(ValueError):
                compare(root)
