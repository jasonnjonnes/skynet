from collections import Counter
from itertools import product
import re
import unittest

from serna.context_trial import ACTIVITIES, ALT, LENGTH, STREAMS, STYLES, TRAIN, design


def words(line):
    return line.lower().rstrip(".?").split()


class ContextDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = design()

    def test_cues_change_binding_without_changing_word_counts(self):
        for style in STYLES:
            pairs = self.data["cues"][style]
            bag = Counter(re.findall(r"\w+", pairs[0][0].lower()))
            for pair, row in zip(pairs, self.data["audit"], strict=True):
                for text, red in zip(pair, (row["red_on"], not row["red_on"]), strict=True):
                    self.assertEqual(Counter(re.findall(r"\w+", text.lower())), bag)
                    lamps = re.findall(r"(red|blue)(?: lamp| light)? is (on|off|lit|dark)", text)
                    colors = ["red", "blue"] if row["order"] else ["blue", "red"]
                    self.assertEqual([c for c, _ in lamps], colors)
                    self.assertEqual([c for c, state in lamps if state in ("on", "lit")],
                                     ["red" if red else "blue"])

    def test_rule_transfers_but_no_single_cue_or_answer_predicts_winner(self):
        self.assertEqual(len(self.data["audit"]), LENGTH * STREAMS)
        for s in range(STREAMS):
            verbs = ALT if s % 2 else ACTIVITIES
            reliable = {}
            for phase, start, stop in (("practice", 0, TRAIN), ("test", TRAIN, LENGTH)):
                rows = self.data["audit"][s*LENGTH+start:s*LENGTH+stop]
                self.assertTrue(all((r["stream"], r["phase"]) == (s, phase) for r in rows))
                self.assertCountEqual(((r["verb"], r["truth"], r["order"], r["red_on"]) for r in rows),
                                      product(verbs, (False, True), (False, True), (False, True)))
                for r in rows:
                    red_wins = r["red_on"] == (r["winner"] == 0)
                    self.assertEqual(reliable.setdefault(r["verb"], red_wins), red_wins)
                self.assertEqual(sum(reliable.values()), 2)
                self.assertCountEqual((r["winner"] for r in rows), [0, 1] * (len(rows)//2))
                for keys in (("verb", "truth"), ("order", "red_on", "truth")):
                    counts = Counter((tuple(r[k] for k in keys), r["winner"]) for r in rows)
                    self.assertTrue(all(counts[k, 0] == counts[k, 1] for k, _ in counts))

    def test_fresh_evidence_agreement_and_held_out_keys(self):
        used, offsets = set(), Counter()
        for i, (pair, row) in enumerate(zip(self.data["examples"], self.data["audit"], strict=True)):
            phase = row["phase"]
            key = self.data[phase + "-key"][offsets[phase]]
            offsets[phase] += 1
            names = set()
            self.assertEqual([len(words(x)) for x in pair[0]], [len(words(x)) for x in pair[1]])
            for j, triple in enumerate(pair):
                prop, direct, link = sorted(map(words, triple), key=len)
                self.assertEqual((link[1], link[-1], prop[1]), (direct[1], prop[0], row["verb"]))
                self.assertEqual(direct[2], row["verb"])
                self.assertEqual(prop[-1] == direct[-1], row["truth"] == (j == row["winner"]))
                names.update((link[1], link[3], prop[0], prop[-1], direct[-1]))
            self.assertEqual(len(names), 5)
            self.assertTrue(names.isdisjoint(used))
            used.update(names)
            self.assertEqual(self.data["questions"][2*i], self.data["questions"][2*i+1])
            for j in range(2):
                facts = list(map(words, self.data["facts"][2*i+j]))
                qs = self.data["questions"][2*i+j]
                self.assertEqual(names.intersection(w for line in facts for w in line), {link[3]})
                self.assertTrue(names.isdisjoint(w for q in qs for w in words(q)))
                via = {f[1]: f[-1] for f in facts if len(f) == 6 and f[3] == link[3]}
                properties = {(f[0], f[1]): f[2] for f in facts if len(f) == 3}
                positive = [properties[via[words(q)[-2]], words(q)[-1]+"s"] for q in qs]
                self.assertEqual(key[j], positive if row["truth"] else ["unknown"]*3)
        self.assertEqual(offsets, {"practice": STREAMS*TRAIN, "test": STREAMS*(LENGTH-TRAIN)})
        for phase in offsets:
            self.assertEqual(len(self.data[phase + "-key"]), offsets[phase])
