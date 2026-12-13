import unittest

import torch

from serna.continual_audit import check_head, compare


class AuditTests(unittest.TestCase):
    def test_exchanging_two_positions_preserves_the_observation_set(self):
        a = torch.tensor([[0,1,2,3], [4,5,6,7]])
        b = torch.tensor([[1,0,2,3], [4,5,6,8]])
        self.assertEqual(compare(a,b), dict(rows=2, different_positions=3,
                                           different_histories=2, different_sets=1))
        for bad in (0, -1, 16):
            a[0,1] = bad
            with self.assertRaises(ValueError):
                compare(a,b)

    def test_saved_policy_must_match_the_intended_source(self):
        trained = dict(weight=torch.ones(1))
        checkpoint = {"inquiry_value.weight":torch.ones(1), "writer.weight":torch.zeros(1)}
        check_head(checkpoint, trained)
        with self.assertRaises(ValueError):
            check_head(checkpoint, dict(weight=torch.zeros(1)))
