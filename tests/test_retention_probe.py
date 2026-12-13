import unittest
from collections import Counter

from serna.retention_probe import panels, summarize
from serna.two_fact_data import TRAIN_PLACES


class RetentionTests(unittest.TestCase):
    def test_blind_key_matches_observations(self):
        data, queries, key = panels(720391, 6)
        self.assertEqual(len(data), 36)
        for i, rows in enumerate(data):
            self.assertEqual(queries[i], queries[i ^ 1])
            self.assertEqual(Counter(" ".join(rows).split()), Counter(" ".join(data[i ^ 1]).split()))
            direct, owners, sites = {}, {}, {}
            for sentence in rows:
                fields = sentence.rstrip(".").split()
                if fields[0] == "The":
                    direct[fields[1]] = fields[-1]
                elif fields[1] in ("owns", "captains"):
                    owners[fields[3]] = fields[0]
                else:
                    sites[fields[0]] = fields[-1]
            for j, q in enumerate(queries[i]):
                color = q.split()[3]
                site = direct[color] if direct else sites[owners[color]]
                self.assertEqual(site, key[i]["answers"][j])
                self.assertNotIn(site, q)
                self.assertNotIn(site, TRAIN_PLACES)
                self.assertNotEqual(site, key[i ^ 1]["answers"][j])

    def test_scoring_counts_independent_pairs(self):
        _, _, key = panels(113, 4)
        results = dict(empty=[["unknown"] * 3 for _ in key],
                       matched=[k["answers"] for k in key],
                       swapped=[key[i ^ 1]["answers"] for i in range(len(key))])
        for domain in ("direct", "familiar", "transfer"):
            stats = summarize(results, key, domain)
            self.assertEqual((stats["empty"], stats["matched"], stats["swapped"]), (0, 24, 0))
            self.assertTrue(stats["swap_reproduced_other_world"])
            self.assertEqual(stats["perfect_pairs"], 4)
            self.assertEqual(stats["changed_with_assignment"], 12)
