"""CPU checks for evidence isolation and per-context rollback of regional edits."""

import unittest
from unittest.mock import patch

import torch

from serna.custom import REGIONS
from serna.subconscious import Subconscious, Synapses
from serna.verification import EditVerifier, evidence, select_memory


class VerificationTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1941)
            self.writer = Subconscious()
            self.verifier = EditVerifier()
        self.batch = 3
        self.regions = len(REGIONS)
        rows = self.batch * self.regions
        rng = torch.Generator().manual_seed(7951)

        def propose(state):
            cue = torch.randn(rows, 12, generator=rng)
            outcome = torch.randn(rows, 8, generator=rng)
            updated, decision = self.writer(state, cue, outcome)
            return self.writer.consolidate(updated, decision)

        self.prior = propose(self.writer.empty(rows, 8, 12))
        self.candidate = propose(self.prior)
        self.scores = tuple(torch.rand(self.batch, 4, generator=rng).clamp_min(1e-6).log().requires_grad_()
                            for _ in range(4))

    def test_evidence_is_per_context(self):
        x = evidence(self.prior, self.candidate, *self.scores)
        self.assertEqual(x.shape, (self.batch, 64))
        self.assertTrue(torch.isfinite(x).all())
        for offset, before, after in ((16, 0, 1), (20, 2, 3)):
            change = self.scores[after] - self.scores[before]
            torch.testing.assert_close(x[:, offset], change.mean(1))
            torch.testing.assert_close(x[:, offset+2], change.amin(1))
            torch.testing.assert_close(x[:, offset+3], change.amax(1))
        for i in range(self.batch):
            rows = slice(i * self.regions, (i + 1) * self.regions)
            prior = Synapses(*(v[rows] for v in self.prior.tensors()))
            candidate = Synapses(*(v[rows] for v in self.candidate.tensors()))
            single = evidence(prior, candidate, *(s[i:i+1] for s in self.scores))
            torch.testing.assert_close(x[i:i+1], single)

    def test_verifier_gradient_does_not_reach_writer_or_scores(self):
        self.assertTrue(self.candidate.fast.requires_grad)
        before = [v.detach().clone() for v in self.writer.parameters()]
        x = evidence(self.prior, self.candidate, *self.scores)
        self.assertFalse(x.requires_grad)
        logits = self.verifier(x)
        self.assertEqual(logits.shape, (self.batch, 4))
        logits.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.verifier.parameters()))
        self.assertTrue(all(s.grad is None for s in self.scores))
        for previous, current in zip(before, self.writer.parameters(), strict=True):
            self.assertIsNone(current.grad)
            self.assertTrue(torch.equal(previous, current))

    def test_mixed_decisions_restore_all_synapses_exactly(self):
        accept = torch.tensor([False, True, False])
        old = [t.detach().clone() for t in self.prior.tensors()]
        new = [t.detach().clone() for t in self.candidate.tensors()]
        selected = select_memory(self.prior, self.candidate, accept)
        for a, b, actual in zip(old, new, selected.tensors(), strict=True):
            self.assertFalse(torch.equal(a, b))
            expected = torch.cat((a[:self.regions], b[self.regions:2*self.regions], a[2*self.regions:]))
            self.assertTrue(torch.equal(actual, expected))
        for before, state in ((old, self.prior), (new, self.candidate)):
            for original, current in zip(before, state.tensors(), strict=True):
                self.assertTrue(torch.equal(original, current))

    def test_untrained_verifier_defers_and_ready_decisions_are_exclusive(self):
        x = evidence(self.prior, self.candidate, *self.scores)
        p = torch.tensor([[.9, .1, .9, .9], [.25, .75, .25, .25], [.45, .55, .45, .45]])
        with patch.object(self.verifier, "forward", return_value=p.logit()):
            waiting = self.verifier.review(x)
            self.assertTrue(waiting.defer.all())
            self.assertFalse(waiting.accept.any() or waiting.reject.any())
            self.verifier.ready.fill_(True)
            review = self.verifier.review(x)
        torch.testing.assert_close(review.probabilities, p)
        outcomes = torch.stack([review.accept, review.reject, review.defer], dim=1)
        self.assertTrue(torch.equal(outcomes, torch.eye(3, dtype=torch.bool)))

    def test_nonfinite_score_logit_or_threshold_defers(self):
        self.verifier.ready.fill_(True)
        scores = [s.detach().clone() for s in self.scores]
        scores[2][0, 1] = float("-inf")
        x = evidence(self.prior, self.candidate, *scores)
        logits = torch.tensor([[5., -5., 5., 5.]]).repeat(self.batch, 1)
        logits[1, 3] = float("nan")
        with patch.object(self.verifier, "forward", return_value=logits):
            review = self.verifier.review(x)
            self.assertEqual(review.defer.tolist(), [True, True, False])
            self.assertEqual(review.accept.tolist(), [False, False, True])
            self.assertFalse(review.reject.any())
            torch.testing.assert_close(review.probabilities[:2], torch.full((2, 4), .5))
            self.verifier.threshold.fill_(float("inf"))
            self.assertTrue(self.verifier.review(x).defer.all())

    def test_one_invalid_region_rolls_back_its_entire_context_only(self):
        n = self.regions
        for j in range(len(self.candidate.tensors())):
            with self.subTest(field=j):
                tensors = [t.detach().clone() for t in self.candidate.tensors()]
                tensors[j][n+1].fill_(float("inf") if j % 2 else float("nan"))
                bad = Synapses(*tensors)
                result = select_memory(self.prior, bad, torch.ones(self.batch, dtype=torch.bool))
                for a, b, chosen in zip(self.prior.tensors(), self.candidate.tensors(), result.tensors(),
                                        strict=True):
                    self.assertTrue(torch.equal(chosen, torch.cat((b[:n], a[n:2*n], b[2*n:]))))

    def test_incompatible_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            evidence(self.prior, self.candidate, *(s[:, :3] for s in self.scores))
        with self.assertRaises(ValueError):
            self.verifier(torch.zeros(3, 63))
        for mask in (torch.ones(3), torch.ones(3, 1, dtype=torch.bool), torch.ones(4, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                select_memory(self.prior, self.candidate, mask)
