"""Check intervention isolation, calibration labels, and the feedback comparison."""
import unittest

import torch

from serna.subconscious import Subconscious
from serna.verification import EditVerifier, Review
from serna.verification_cases import practice, propose, labels
from serna.verification_exam import guarded
from serna.verification_feedback import credit, trial


class VerificationStudyTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(118)
            self.writer = Subconscious()
            self.verifier = EditVerifier().eval().requires_grad_(False)
            self.verifier.ready.fill_(True)

    def test_proposals_do_not_read_a_query_or_future_key(self):
        blocks = list(practice(1773, 6, 7, "cpu", 2))
        x, y, q, target = blocks[0]
        prior = self.writer.empty(len(x), y.size(2), x.size(2))
        candidate, sample, _ = propose(self.writer, prior, x, y)
        self.assertEqual(sample.shape, (6, 64))
        self.assertFalse(sample.requires_grad)
        self.assertEqual(labels(prior, candidate, q, target).shape, (6, 4))
        self.assertFalse(torch.equal(blocks[1][3], blocks[2][3]))
        q.zero_()
        target.neg_()
        second, again, _ = propose(self.writer, prior, x, y)
        self.assertTrue(torch.equal(sample, again))
        self.assertTrue(torch.equal(candidate.fast, second.fast))

    def test_matched_counterfactual_arms_keep_verifier_detached(self):
        original = {k: v.clone() for k, v in self.verifier.state_dict().items()}
        for arm in ("feedback", "uniform", "shuffled"):
            self.writer.zero_grad(set_to_none=True)
            cost, gain, votes = trial(self.writer, self.verifier, practice(174, 8, 7, "cpu", 3), arm)
            cost.backward()
            self.assertTrue(torch.isfinite(cost))
            self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in self.writer.parameters()))
            self.assertFalse(gain.requires_grad)
            self.assertEqual(tuple(votes.shape), (32, 3))
            self.assertTrue((votes.sum(1)==1).all())
            self.assertTrue(all(p.grad is None for p in self.verifier.parameters()))
            torch.testing.assert_close(self.verifier.state_dict(), original, atol=0, rtol=0)
        votes = Review(torch.zeros(3, 4), *torch.eye(3, dtype=torch.bool))
        a = credit(votes, "feedback")
        b = credit(votes, "shuffled")
        self.assertTrue(torch.equal(a.sort().values, b.sort().values))
        self.assertFalse(torch.equal(a, b))
        self.assertEqual(a.mean().item(), 1.)
        self.assertTrue(a[1] > a[2] > a[0])

    def test_path_gate_agrees_with_original_when_all_approved(self):
        from serna.circuit_panels import unpack
        from serna.circuit_exam import learner_snapshots
        from serna.verification_paths import verified_matrices
        x = unpack(torch.arange(4*32)).view(4,32,12)
        y = -x
        self.verifier.threshold.zero_()
        original = learner_snapshots(self.writer, x, y, (32,))[32]
        verified = verified_matrices(self.writer, self.verifier, x, y)
        torch.testing.assert_close(verified, original, atol=0, rtol=0)

    def test_every_proposal_rejected_restores_first_state(self):
        from serna.circuit_panels import pack, unpack
        states = unpack(torch.arange(4*16)).view(4,16,12)
        self.verifier.threshold.fill_(1.)
        result = guarded(self.writer, self.verifier, states, -states, states, torch.Generator())
        self.assertFalse(result["audit/accept"].any())
        for arm in ("random", "gated", "slow_gated"):
            self.assertTrue(torch.equal(pack(states), result[arm].long()))
