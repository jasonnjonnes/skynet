from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from serna.context_modifier import MARKERS, modify, partition
from serna.context_trial import LENGTH, STREAMS, TRAIN, design, get
from serna.transfer_memory import words


class ModifierTests(unittest.TestCase):
    def test_negation_edits_stimulus_only(self):
        pair=["The red lamp is on. The blue lamp is off.",
              "The red lamp is off. The blue lamp is on."]
        negated=modify(pair,"not",True,"scope")
        label=modify(pair,"not",True,"label")
        self.assertIn("not true that the red lamp is off",negated[0])
        self.assertIn("The red lamp is on",label[0])
        self.assertEqual(Counter(words(negated[0])),Counter(words(negated[1])))

    def test_same_budget_and_unseen_verb_marker_combinations(self):
        data=design()
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("cues","examples"):
                (root/(name+".json")).write_text(json.dumps(data[name]))
            partition(root)
            lessons,tests=get(root,"modifier-practice"),get(root,"modifier-exam")
        for s in range(STREAMS):
            plain, extra=lessons[s]
            self.assertCountEqual(plain+[j for j,_ in extra],range(TRAIN))
            for m in MARKERS:
                train_actions=[data["audit"][s*LENGTH+j]["verb"] for j,c in extra if f" {m} " in c[0]]
                held=[data["audit"][s*LENGTH+TRAIN+j]["verb"] for j,*_ in tests[s][m]]
                self.assertEqual(len(train_actions),2)
                self.assertEqual(len(set(train_actions)),2)
                self.assertEqual(len(held),16)
                self.assertEqual(len(set(held)),2)
                self.assertTrue(set(held).isdisjoint(train_actions))
