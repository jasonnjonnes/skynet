import unittest

from serna.feedback_replay import SPAN, order
from serna.feedback_trial import ACTIVITIES, ALT, LENGTH, STREAMS, TRAIN, design


def tokens(lines):
    return {word for line in lines for word in line.lower().rstrip(".?").split()}


class FeedbackDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = design()

    def test_novel_rules_and_matched_counterfactuals(self):
        data, rules = self.data, set()
        for i, groups in enumerate(data["examples"]):
            evidence = [line for group in groups for line in group]
            a, b = data["facts"][2*i:2*i+2]
            q, other = data["questions"][2*i:2*i+2]
            self.assertEqual(q, other)
            self.assertCountEqual(" ".join(a).split(), " ".join(b).split())
            self.assertNotEqual(sorted(a), sorted(b))
            rule = next(s.split()[3] for s in evidence if " is " in s)
            self.assertNotIn(rule, rules)
            rules.add(rule)
            for lines, count in ((evidence, 4), (a, 3), (b, 3)):
                self.assertEqual(sum(f" is {rule} by " in s for s in lines), count)
            self.assertEqual(tokens(evidence) & tokens(a + b + q), {"a", "is", "by", rule})
            left, right = data["key"][i]
            if left[0] == "unknown":
                self.assertEqual(left + right, ["unknown"] * 6)
            else:
                self.assertNotIn("unknown", left + right)
                self.assertTrue(all(x != y for x, y in zip(left, right, strict=True)))
        self.assertEqual(len(rules), LENGTH * STREAMS)

    def test_switches_and_held_out_balance(self):
        data = self.data
        conditions, stochastic_matches = set(), []
        for stream, schedule in enumerate(data["schedule"]):
            activities = ACTIVITIES if stream % 2 == 0 else ALT
            conditions.add((activities, schedule["stochastic"]))
            self.assertNotEqual(schedule["initial"], schedule["later"])
            self.assertTrue(0 < schedule["switch"] < TRAIN)
            signs = []
            for t in range(LENGTH):
                i = stream * LENGTH + t
                carries = data["key"][i][0][0] != "unknown"
                signs.append(carries)
                bad = schedule["initial"] if t < schedule["switch"] else schedule["later"]
                inverted, seen = set(), []
                for triple in data["examples"][i]:
                    rows = [s.lower().rstrip(".").split() for s in triple]
                    bridge, verb, x = next(r for r in rows if len(r) == 3)
                    _, subject, action, y = next(r for r in rows if len(r) == 4)
                    link = next(r for r in rows if len(r) == 6)
                    self.assertEqual((subject, bridge, action), (link[1], link[-1], verb))
                    seen.append(verb)
                    if (x == y) != carries:
                        inverted.add(verb)
                self.assertCountEqual(seen, activities)
                if schedule["stochastic"]:
                    stochastic_matches.append(inverted == {bad})
                else:
                    self.assertEqual(inverted, {bad})
            self.assertEqual(sum(signs[:TRAIN]), TRAIN // 2)
            self.assertEqual(sum(signs[TRAIN:]), (LENGTH - TRAIN) // 2)
        self.assertEqual(conditions, {(a, j) for a in (ACTIVITIES, ALT) for j in (False, True)})
        self.assertTrue(0 < sum(stochastic_matches) < len(stochastic_matches))

    def test_replay_compares_same_tasks_at_both_positions(self):
        for switch in range(13,20):
            early, later = [], []
            for a in range(2):
                for b in range(2):
                    seq = order(switch,a,b)
                    self.assertEqual(len(set(seq)),4*SPAN)
                    self.assertLess(max(seq),TRAIN)
                    self.assertEqual([i>=switch for i in seq], ([False]*SPAN+[True]*SPAN)*2)
                    early.extend(seq[SPAN:2*SPAN])
                    later.extend(seq[3*SPAN:])
            self.assertCountEqual(early,later)
