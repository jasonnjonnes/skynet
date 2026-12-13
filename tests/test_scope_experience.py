from collections import Counter
import re
import unittest

import torch

from serna.scope_experience import exam_panels, index, practice_panels


def bag(text):
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


class ScopeExperienceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.practice = practice_panels()
        cls.exam = exam_panels()

    def test_balanced_grids_and_query_independent_reports(self):
        for panels in (self.practice, self.exam):
            for n, (name, rows) in enumerate(panels.items()):
                with self.subTest(panel=n):
                    self.assertEqual(len(rows), 8)
                    self.assertEqual(len(set(rows)), 8)
                    self.assertEqual(sorted(Counter(q for q, _, _ in rows).values()), [4, 4])
                    for _, a, b in rows:
                        self.assertTrue(a != b and bag(a) == bag(b))
                    for left, right in zip(rows[::2], rows[1::2], strict=True):
                        self.assertTrue(left[0] != right[0])
                        # The single-lamp label control changes the lamp itself.
                        if name != "label":
                            self.assertTrue(left[1:] == right[1:])

    def test_index_is_a_shared_table_of_separate_inputs(self):
        for panels in (self.practice, self.exam):
            texts, refs = index(panels)
            self.assertTrue(texts == sorted({t for rows in panels.values() for row in rows for t in row}))
            self.assertEqual(set(refs), set(panels))
            for name, ids in refs.items():
                self.assertEqual((ids.dtype, tuple(ids.shape)), (torch.long, (8, 3)))
                self.assertTrue(((ids >= 0) & (ids < len(texts))).all())
                reconstructed = [tuple(texts[i] for i in row) for row in ids.tolist()]
                self.assertTrue(reconstructed == panels[name])
                if name != "label":
                    self.assertTrue(torch.equal(ids[::2, 1:], ids[1::2, 1:]))

    def test_matched_panels_change_only_the_query(self):
        for panels, prefix, partner in ((self.practice, "place", "form"),
                                        (self.exam, "reference_", "matched_")):
            _, refs = index(panels)
            names = [k for k in refs if k.startswith(prefix)]
            self.assertTrue(names)
            for name in names:
                a, b = refs[name], refs[partner + name.removeprefix(prefix)]
                self.assertTrue(torch.equal(a[:, 1:], b[:, 1:]))
                self.assertTrue((a[:, 0] != b[:, 0]).all())

    def test_new_exam_bodies_are_held_out(self):
        def bodies(rows):
            return {text.casefold() for _, a, b in rows for text in (a, b)}

        seen = {text for rows in self.practice.values() for text in bodies(rows)}
        self.assertTrue(self.exam["canonical"] == self.practice["canonical"])
        for prefix in ("direct_", "reference_", "matched_"):
            new = [rows for name, rows in self.exam.items() if name.startswith(prefix)]
            self.assertTrue(new)
            self.assertTrue(all(seen.isdisjoint(bodies(rows)) for rows in new))
