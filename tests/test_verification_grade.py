"""Synthetic grading fixtures only. No model or trial artifacts are needed."""

import json
import unittest

import torch

from serna.verification_grade import ARMS, CONDITIONS, SEEDS, audit_summary, report, transaction_counts


class VerificationGradeTests(unittest.TestCase):
    def test_harm_gain_and_ties_are_measured_by_whole_state_count(self):
        truth = torch.zeros(2, 4, dtype=torch.long)

        def packed(counts):
            return (torch.arange(4) >= torch.tensor(counts)[..., None]).short()

        old = packed([[4, 1, 2, 1], [2, 2, 2, 2]])
        new = packed([[3, 2, 2, 4], [1, 0, 4, 2]])
        new[0, 2] = new[0, 2].flip(0)  # Different successes with the same correct count.
        accepted = torch.tensor([[True, True, True, False], [False, False, False, False]])
        rejected = torch.tensor([[False, False, False, True], [False, True, False, False]])
        stats = audit_summary(transaction_counts(truth, old, new, accepted, rejected))
        self.assertEqual(stats["total"], 8)
        self.assertEqual(stats["coverage"], 5/8)
        self.assertEqual(stats["acceptance_rate"], 3/8)
        self.assertEqual(stats["deferred"], 3)
        self.assertEqual(stats["blocked_harmful"], 2)
        self.assertEqual(stats["blocked_helpful"], 2)
        self.assertEqual(stats["accepted_tied"], 1)
        self.assertEqual(stats["false_positives"], 1)
        self.assertEqual(stats["false_negatives"], 2)

    def test_invalid_audit_entries_are_rejected(self):
        truth = torch.zeros(1, 4, dtype=torch.long)
        codes = torch.zeros(1, 4, 4, dtype=torch.int16)
        yes = torch.ones(1, 4, dtype=torch.bool)
        with self.assertRaises(ValueError):
            transaction_counts(truth, codes, codes, yes, yes)
        for bad in (codes[:, :3], codes.float(), codes-1, codes+4096):
            with self.assertRaises(ValueError):
                transaction_counts(truth, bad, codes, yes, ~yes)

    def test_paired_world_comparison_averages_seeds_and_conditions(self):
        truth = torch.arange(24).reshape(3, 2, 4)
        right = truth.flatten(0, 1).short()
        wrong = right ^ 1
        decisions = {}
        for condition in CONDITIONS:
            for seed in SEEDS:
                prefix = f"{condition}/{seed}/"
                for arm in ARMS:
                    decisions[prefix + arm] = right if arm == "feedback" else wrong
                for field in ("candidate", "prior"):
                    decisions[prefix + "audit/" + field] = right[:, None].expand(-1, 4, -1)
                for field in ("accept", "reject"):
                    decisions[prefix + "audit/" + field] = torch.zeros(6, 4, dtype=torch.bool)
        # Only the first world of one seed in a single scenario improves.
        decisions["clean/7/gated"] = torch.cat((right[:2], wrong[2:]))
        result = report(decisions, truth)
        json.dumps(result, allow_nan=False)
        self.assertAlmostEqual(result["primary"]["difference"], 1/36)
        for bound in result["primary"]["interval"]:
            self.assertAlmostEqual(bound, 1/36)  # One world per bootstrap stratum.
        self.assertAlmostEqual(result["primary"]["by_family"]["switch"], 1/12)
        self.assertAlmostEqual(result["primary"]["by_seed"]["7"], 1/12)
        clean = result["conditions"]["clean"]
        self.assertAlmostEqual(clean["accuracy"]["gated"]["mean"], 1/9)
        self.assertEqual(clean["accuracy"]["gated"]["by_seed"]["7"]["switch"], 1.)
        self.assertEqual(result["overall"]["paired"]["feedback_minus_uniform"]["difference"], 1.)
        self.assertEqual(result["overall"]["audit"]["deferred_tied"], 6*4*3*4)
