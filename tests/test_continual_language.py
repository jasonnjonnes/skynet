"""Tiny CPU regional model. Synthetic documents are confined to a temp folder."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.continual_language import SOURCES, _panel, _replay, _write, benchmark
from serna.custom import CustomSerena, SerenaConfig
from serna.language import _logits
from serna.neural_verifier import NeuralVerifier


class Tokenizer:
    def token_to_id(self, name):
        assert name == "<bos>"
        return 1

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(text.encode("ascii")))

    def get_vocab_size(self):
        return 128


class LanguageBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(712611)
            self.core = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        self.core.eval().requires_grad_(False)
        self.core.verifier.ready.fill_(True)
        self.core.enable_batched()
        self.tok = Tokenizer()
        self.system = self.core.verified_learner(self.tok.get_vocab_size())
        self.writer = deepcopy(self.core.native_writer).train().requires_grad_(True)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for src in SOURCES:
            (self.root/src).mkdir()
        self.documents("X")

    def documents(self, variant):
        for index, src in enumerate(SOURCES):
            prefix = f"doc{index}"
            # Different first four characters in each document, with a
            # four-character gap before the continuation.
            train = f"{prefix} skip"[:8] + f"{variant}zz{index}"
            (self.root/src/"train.txt").write_text(train + "\n")
            rows = [f"guard{i:02d}" for i in range(64)]
            rows.extend([train.upper(), f"{prefix} already seen",
                         f"{variant}zz{index} same continuation",
                         f"{variant}a{index}1 test", f"{variant}a{index}2 test"])
            (self.root/src/"validation.txt").write_text("\n".join(rows))

    def run_test(self, **kwargs):
        return benchmark(self.system, self.tok, self.writer, steps=2, length=4, documents=4,
                         data=self.root, batch=3, **kwargs)

    def test_split_excludes_documents_prefixes_and_suffixes(self):
        rows, later, ids, _, spans = _panel(self.root, self.tok, "train", 2, 4)
        self.assertEqual(rows[0].tolist(), [1, *b"doc0"])
        self.assertEqual(later[0].tolist(), [1, *b"Xzz0"])
        held, _, held_ids, _, _ = _panel(self.root, self.tok, "validation", 4, 4, ids, spans)
        self.assertFalse(set(ids) & set(held_ids))
        self.assertEqual(held.tolist(), [[1, *v] for v in (b"Xa01",b"Xa11",b"Xa02",b"Xa12")])
        with self.assertRaises(ValueError):
            _panel(self.root, self.tok, "validation", 5, 4, ids, spans)

    def test_matches_budget_and_does_not_train_source_or_native_writer(self):
        core = {k:v.clone() for k,v in self.core.state_dict().items()}
        original = {k:v.clone() for k,v in self.writer.state_dict().items()}
        grad = next(self.writer.parameters())
        grad.grad = torch.ones_like(grad)
        with torch.no_grad(), patch.object(self.core.native_writer, "observe",
                                           side_effect=AssertionError("Wrong writer")):
            report = self.run_test()
        json.dumps(report, allow_nan=False)
        self.assertIs(self.system.optimizer, self.core.native_writer)
        self.assertTrue(self.writer.training)
        self.assertTrue(torch.equal(grad.grad, torch.ones_like(grad)))
        self.assertTrue(all(p.grad is None for p in self.core.parameters()))
        torch.testing.assert_close(original, self.writer.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(core, self.core.state_dict(), rtol=0, atol=0)
        self.assertEqual(report["support_tokens"], 8)
        self.assertEqual(report["writer_observations"], 8)
        self.assertEqual(report["adamw_updates"], 2)
        self.assertEqual(report["adapter_parameters"], self.system.empty(1).fast.numel())
        self.assertEqual(len(set(report["weight_sha256"].values())), 4)
        for key, count in (("heldout",16), ("continuation",8)):
            results = report[key]
            self.assertTrue(all(a["tokens"] == count for a in results["arms"].values()))
            gap = results["arms"]["adamw"]["nll"] - results["arms"]["writer"]["nll"]
            self.assertAlmostEqual(results["comparisons"]["writer_minus_adamw"]["nll_gain"], gap)

    def test_exam_substitution_leaves_adapters_identical(self):
        a = self.run_test()
        self.documents("Y")
        b = self.run_test()
        self.assertEqual(a["support_sha256"], b["support_sha256"])
        self.assertEqual(a["weight_sha256"], b["weight_sha256"])
        for key in ("heldout", "continuation"):
            self.assertNotEqual(a[key]["sha256"], b[key]["sha256"])

    def test_verifier_advises_both_matrices_without_touching_parameters_or_controls(self):
        guard = NeuralVerifier(self.core.verifier, width=24).train()
        original = deepcopy(guard.state_dict())
        prior = self.run_test()
        self.assertNotIn("verifier", prior)
        report = self.run_test(verifier=guard)
        json.dumps(report, allow_nan=False)
        self.assertTrue(guard.training)
        self.assertTrue(all(p.grad is None for p in guard.parameters()))
        torch.testing.assert_close(guard.state_dict(), original, rtol=0, atol=0)
        self.assertEqual(report["verifier"]["tokens"], 8)
        self.assertGreater(report["verifier"]["min_rate"], 0)
        self.assertLess(report["verifier"]["max_rate"], 1)
        self.assertTrue(0 <= report["verifier"]["brier"] <= 1)
        self.assertTrue(0 <= report["verifier"]["raw_brier"] <= 1)
        for name in ("base", "adamw"):
            self.assertEqual(prior["weight_sha256"][name], report["weight_sha256"][name])
        for name in ("writer", "slow"):
            self.assertNotEqual(prior["weight_sha256"][name], report["weight_sha256"][name])
            self.assertNotEqual(report["weight_sha256"]["base"], report["weight_sha256"][name])
        self.documents("Y")
        changed = self.run_test(verifier=guard)
        self.assertEqual(report["weight_sha256"], changed["weight_sha256"])
        self.assertEqual(report["verifier"], changed["verifier"])

    def test_prediction_precedes_feedback_and_ignores_current_and_future_answers(self):
        guard = NeuralVerifier(self.core.verifier, width=24).eval()
        def forecasts(tokens):
            with (patch.object(guard, "predict", wraps=guard.predict) as predict,
                  patch.object(guard, "assess", wraps=guard.assess) as assess):
                _write(self.system, torch.tensor([tokens]), guard)
                self.assertEqual(predict.call_count, len(tokens)-1)
                self.assertEqual(assess.call_count, predict.call_count)
                return predict.call_args_list, assess.call_args_list

        a, aa = forecasts([1, 2, 3, 4, 5])
        b, bb = forecasts([1, 2, 3, 6, 7])
        for i in range(3):
            torch.testing.assert_close(a[i].args, b[i].args)
        self.assertEqual(aa[2].args[4].shape, (1, 64))
        self.assertFalse(torch.equal(aa[2].args[4], bb[2].args[4]))
        self.assertFalse(torch.equal(a[3].args[0], b[3].args[0]))
        self.assertFalse(self.core.blocks[-1]._forward_pre_hooks)

    @torch.no_grad()
    def test_final_block_replay_agrees_with_complete_forward(self):
        inputs = torch.tensor([[1, 5, 8, 2]])
        memory = self.system.empty(1)
        memory.fast.fill_(.05)
        recorded = []
        handle = self.core.blocks[-1].register_forward_pre_hook(lambda _, args: recorded.append(args[0]))
        try:
            ref = _logits(self.core, inputs, self.system.vocabulary,
                          core_edits=self.system.edits(memory))
        finally:
            handle.remove()
        torch.testing.assert_close(_replay(self.system, recorded[0], memory), ref)
        for end in range(1, 5):
            replay = _replay(self.system, recorded[0][:, :end], memory, last_only=True)
            torch.testing.assert_close(replay, ref[:, end-1:end])

    def test_refuse_inference_mode_or_unfrozen_model(self):
        with self.assertRaises(ValueError), torch.inference_mode():
            self.run_test()
        self.core.tokens.weight.requires_grad_(True)
        with self.assertRaises(ValueError):
            self.run_test()
