from collections import Counter
import unittest

import torch

from serna.transfer_evidence import apply, demonstrations, relation_address
from serna.transfer_memory import HALF, ROW, signature, words


class TransferEvidenceTests(unittest.TestCase):
    def test_experiences_hold_vocabulary_fixed(self):
        observed, reverse = demonstrations(), demonstrations(reverse=True)
        self.assertNotEqual(observed, reverse)
        self.assertEqual(len(observed), 216)
        self.assertEqual(Counter(" ".join(observed).split()), Counter(" ".join(reverse).split()))
        self.assertFalse(set("copper conducts wire electricity reflect glass".split()) &
                         set(words(" ".join(observed))))

    def test_only_transfer_coefficient_can_change(self):
        class FixedRoles:
            def roles(self, lex, ids):
                roles = torch.zeros(len(ids), 5, ids.size(1))
                roles[:, 0, 0] = roles[:, 2, -1] = 1.
                return roles, None

        class Batch:
            entity = torch.stack([signature(str(i)) for i in range(7)])

        lex, net = Batch(), FixedRoles()
        ids = torch.tensor([[[1, 2, 3], [4, 2, 5], [1, 6, 3]]])
        keys = relation_address(net, lex, ids[0])
        self.assertTrue(torch.equal(keys[0], keys[1]))
        self.assertFalse(torch.equal(keys[1], keys[2]))
        evidence = torch.cat((keys[:2], torch.tensor([[0.], [1.]])), 1)
        bank = torch.zeros(1, 3, ROW)
        new = apply(net, lex, ids, bank, evidence)
        expected = torch.zeros_like(bank)
        expected[0, :2, 3*HALF] = .5
        self.assertTrue(torch.equal(new, expected))
        self.assertEqual(int(bank.count_nonzero()), 0)
