from collections import Counter
from itertools import product
import re
import unittest

import torch

from serna.context_trial import LENGTH, STREAMS, TRAIN, design
from serna.scope_trial import CANONICAL, first_is_on, grid, practice_indices


def lamp_states(text):
    clauses = re.findall(r"The (\w+) lamp is (not )?(on|off)\.", text)
    return {color: (state == "on") != bool(negation) for color, negation, state in clauses}


class ScopeDesignTests(unittest.TestCase):
    def test_negation_changes_both_lamps_without_changing_words(self):
        labels = first_is_on()
        self.assertEqual((labels.dtype, tuple(labels.shape)), (torch.bool, (8,)))
        for colors in (("red", "blue"), ("green", "amber")):
            rows = grid(CANONICAL, colors)
            for (query, a, b), (x, y, index), label in zip(
                    rows, product((0, 1), repeat=3), labels.tolist(), strict=True):
                self.assertEqual(query, colors[index])
                self.assertCountEqual(a.split(), b.split())
                self.assertEqual(lamp_states(a), {colors[0]: not x, colors[1]: bool(y)})
                self.assertEqual(lamp_states(b), {colors[0]: bool(x), colors[1]: not y})
                self.assertEqual(lamp_states(a)[query], label)
                self.assertEqual(lamp_states(b)[query], not label)

    def test_query_switch_preserves_evidence_and_sometimes_changes_answer(self):
        rows = grid(CANONICAL, ("red", "blue"))
        labels = first_is_on().tolist()
        for i in range(0, 8, 2):
            self.assertEqual(rows[i][1:], rows[i+1][1:])
            self.assertNotEqual(rows[i][0], rows[i+1][0])
            literals = re.findall(r"\b(on|off)\b", rows[i][1])
            self.assertEqual(labels[i] != labels[i+1], literals[0] == literals[1])
        for offset in (0, 1):
            self.assertCountEqual(labels[offset::2], [True, True, False, False])

    def test_each_practice_activity_sees_the_entire_grid_once(self):
        source = [{"verb": r["verb"]} for r in design()["audit"]]
        indices = practice_indices(source)
        self.assertEqual((indices.dtype, tuple(indices.shape)), (torch.long, (STREAMS, TRAIN)))
        for s, row in enumerate(indices.tolist()):
            practice = source[s*LENGTH:s*LENGTH+TRAIN]
            verbs = {r["verb"] for r in practice}
            self.assertEqual(len(verbs), 4)
            observed = Counter((r["verb"], i) for r, i in zip(practice, row, strict=True))
            self.assertEqual(observed, Counter(product(verbs, range(8))))
