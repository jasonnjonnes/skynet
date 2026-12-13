"""CPU-only integration tests for the frozen core, writer and edit verifier."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, models, pre_tokenizers

from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.subconscious_regional import RegionalLearner
from serna.verification import Review, evidence
from serna.verified_regional import OBSERVATIONS, adjudicate, evaluate, make_reader, propose
from serna.world_sensor import WORDS


class VerifiedRegionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(414)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        core.eval().requires_grad_(False)
        core.enable_batched()
        vocabulary = ["<pad>", "<bos>", "<eos>", "<unk>"] + WORDS["test_state"][:30]
        vocabulary += "Ana Jo Dan walked arrived at the Today went to Yesterday".split()
        self.tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocabulary)}, unk_token="<unk>"))
        self.tok.pre_tokenizer = pre_tokenizers.Whitespace()
        self.system = RegionalLearner(core, core.native_writer, inputs=4, outputs=3,
                                      vocabulary=self.tok.get_vocab_size())
        self.observations = [
            (make_reader(self.system, self.tok, [template.format(n) for n in ("Ana", "Jo", "Dan")]),
             torch.tensor([4+i, 8+i, 12+i]))
            for i, template in enumerate(OBSERVATIONS)]

    def test_paired_evidence_scores_fixed_memories_before_any_vote(self):
        system = self.system
        read, token = self.observations[0]
        prior, _ = system.learn(system.empty(3), read(None), token)
        saved = [t.clone() for t in prior.tensors()]
        with patch.object(system.model.verifier, "review", side_effect=AssertionError("premature vote")):
            candidate, features = propose(system, self.observations, prior)
        self.assertEqual((features.shape, features.dtype), ((3, 64), torch.float32))
        self.assertFalse(features.requires_grad)
        self.assertTrue(torch.equal(candidate.count, prior.count + 4))
        self.assertFalse(torch.equal(prior.slow, candidate.slow))
        self.assertFalse(torch.equal(candidate.fast, candidate.slow))
        torch.testing.assert_close(prior.tensors(), tuple(saved), atol=0, rtol=0)

        def scores(state):
            return torch.stack([-F.cross_entropy(fn(state).logits, y, reduction="none")
                                for fn, y in self.observations], dim=1)

        expected = evidence(prior, candidate, scores(prior), scores(candidate),
                            scores(prior.reset_to_slow()), scores(candidate.reset_to_slow()))
        torch.testing.assert_close(features, expected)
        with self.assertRaises(ValueError):
            propose(system, self.observations[:3], prior)

    def test_vote_commits_or_restores_every_field_for_all_six_regions(self):
        system = self.system
        read, token = self.observations[0]
        prior, _ = system.learn(system.empty(3), read(None), token, consolidate=True)
        candidate, features = propose(system, self.observations, prior)
        # A fresh verifier must defer every row.
        closed, decision = adjudicate(system, prior, candidate, features)
        self.assertTrue(decision.defer.all())
        torch.testing.assert_close(closed.tensors(), prior.tensors(), atol=0, rtol=0)
        accept, reject, defer = torch.eye(3, dtype=torch.bool)
        votes = Review(torch.full((3, 4), .5), accept, reject, defer)
        with patch.object(system.model.verifier, "review", return_value=votes):
            selected, _ = adjudicate(system, prior, candidate, features)
        n = len(REGIONS)
        for s, new, old in zip(selected.tensors(), candidate.tensors(), prior.tensors(), strict=True):
            self.assertTrue(torch.equal(s[:n], new[:n]))
            self.assertTrue(torch.equal(s[n:], old[n:]))
        self.assertTrue(torch.equal(read(selected).logits[1:], read(prior).logits[1:]))

    def test_session_api_withholds_unverified_edits(self):
        model = self.system.model
        with self.assertRaises(ValueError):
            model.verified_learner(self.tok.get_vocab_size())
        model.verifier.ready.fill_(True)
        model.verifier.threshold.fill_(1.)
        session = model.verified_learner(self.tok.get_vocab_size())
        prior = session.empty(2)
        obs = [(make_reader(session, self.tok, ["Ana walked", "Jo went"]), torch.tensor([7, 9]))]*4
        held, vote = session.verified_update(obs, prior)
        self.assertFalse(vote.accept.any())
        torch.testing.assert_close(held.tensors(), prior.tensors(), atol=0, rtol=0)
        model.verifier.threshold.zero_()
        kept, vote = session.verified_update(obs, held)
        self.assertTrue(vote.accept.all())
        self.assertTrue(kept.slow.count_nonzero() > 0)

    def test_standalone_tokenizer_integrity(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from serna.verification_package import include_tokenizer
        from serna.verified_regional import checkpoint_tokenizer
        with TemporaryDirectory() as folder:
            path = Path(folder)
            include_tokenizer(path, self.tok)
            self.assertEqual(checkpoint_tokenizer(path).to_str(), self.tok.to_str())
            (path / "tokenizer.json").write_bytes(b"wrong tokenizer")
            with self.assertRaises(ValueError):
                checkpoint_tokenizer(path)

    def test_primary_probe_uses_real_core_and_restores_logits(self):
        model = self.system.model
        model.verifier.ready.fill_(True)
        model.verifier.threshold.zero_()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        report = evaluate(self.system, self.tok)
        self.assertEqual(report["contexts"], 15)
        self.assertEqual(set(report["gates"]), {"matched", "shuffled"})
        self.assertTrue(all(g["accept"] == 15 for g in report["gates"].values()))
        panels = report["panels"]
        self.assertEqual(set(panels), {"familiar", "reworded", "shuffled", "unrelated"})
        for scores in panels.values():
            self.assertEqual(scores["never"], scores["base"])
            self.assertEqual(scores["fast"], scores["veto"])
            self.assertEqual(scores["slow"], scores["slow_veto"])
            self.assertEqual(len(scores["base"]["gains"]), 15)
        self.assertEqual(panels["shuffled"]["base"], panels["reworded"]["base"])
        self.assertTrue(report["exact_rollback"] and report["parameters_unchanged"])
        torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
