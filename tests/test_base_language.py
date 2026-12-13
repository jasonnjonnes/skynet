import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from serna.base_language import learn_text, pretrain_text, _StudyRows
from serna.base_plasticity import FullCoreEditor
from serna.custom import CustomSerena, SerenaConfig
from serna.language_consolidation import _learn
from serna.neural_verifier import NeuralVerifier


class _Tokenizer:
    def token_to_id(self, name):
        return 1 if name == "<bos>" else None

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(text.encode("ascii")))


class BaseLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(591)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = SimpleNamespace(writer=core.native_writer,
                                  verifier=NeuralVerifier(core.verifier, width=24).eval())
            self.base = SimpleNamespace(core=core, net=net, system=core.verified_learner(128),
                                        editor=FullCoreEditor(core), tokenizer=_Tokenizer(),
                                        refresh=Mock())

    def test_windows_include_tails_once_and_never_cross_documents(self):
        rows = _StudyRows(self.base, ["ABCDE", "F", "GHIJ"], 2, 3)
        self.assertEqual([x.tolist() for x in rows],
                         [[1,65,66], [66,67,68], [68,69], [1,70], [1,71,72], [72,73,74]])
        self.assertEqual([len(g) for g in rows.split(3)], [2, 2, 2])
        self.assertEqual(rows.tokens, 10)

    def test_guided_commit_matches_real_writer_and_neural_feedback(self):
        base = self.base
        before = {k:v.clone() for k,v in base.core.state_dict().items()}
        texts = ["Sea.", "Sky."]
        proposals, metrics = _learn(base.system, base.net.writer, base.net.verifier,
                                    torch.tensor([[1, *s.encode()] for s in texts]), 2, 8)
        with proposals["guided"].preview(base.core):
            expected = base.core.blocks[-1].output.weight.clone()
        report = learn_text(base, texts, length=4, batch=2, per_region=8)
        self.assertEqual(report["verifier"], metrics)
        self.assertEqual(report["tokens"], metrics["tokens"])
        self.assertEqual(report["tokens"], 8)
        self.assertGreater(report["guided_vs_replay"], 0)
        self.assertTrue(torch.equal(expected, base.core.blocks[-1].output.weight))
        count = int((expected != before[report["parameter"]]).sum())
        self.assertEqual(report["changed"], count)
        self.assertGreater(count, 0)
        self.assertLessEqual(count, 32)
        for k, v in base.core.state_dict().items():
            if k != report["parameter"]:
                self.assertTrue(torch.equal(v, before[k]), k)
        self.assertNotIn("Sea.", json.dumps(report))
        base.refresh.assert_called_once_with()

    def test_ragged_feedback_and_failed_refresh_restores_weights(self):
        base = self.base
        weight = base.core.blocks[-1].output.weight
        before = weight.clone()
        base.refresh.side_effect = [RuntimeError("refresh failed"), None]
        with self.assertRaisesRegex(RuntimeError, "refresh failed"):
            learn_text(base, ["Hello", "Earth!"], length=4)
        self.assertTrue(torch.equal(weight, before))
        self.assertEqual(base.refresh.call_count, 2)

    def test_single_token_tail_gets_feedback_without_padding(self):
        report = learn_text(self.base, ["ABCDE", "F"], length=4)
        self.assertEqual(report["windows"], 3)
        self.assertEqual(report["tokens"], 6)
        self.assertEqual(report["verifier"]["tokens"], 6)

    def test_explicit_pretraining_can_reach_earlier_packed_weights(self):
        base = self.base
        name = "blocks.0.skills.0.0.weight"
        p = dict(base.core.named_parameters())[name]
        before = p.detach().clone()
        retained = torch.ones_like(base.core.tokens.weight)
        base.core.tokens.weight.grad = retained
        report = pretrain_text(base, "Hello world!", names=[name], length=5, lr=.2, budget=6)
        self.assertEqual(report["parameters_with_gradients"], p.numel())
        self.assertEqual(report["tokens"], 12)
        self.assertGreater(report["changed"], 0)
        self.assertLessEqual(report["changed"], 6)
        self.assertFalse(torch.equal(p, before))
        self.assertIsNone(p.grad)
        self.assertIs(base.core.tokens.weight.grad, retained)
        self.assertFalse(base.core.training)
        self.assertFalse(any(t.requires_grad for t in base.core.parameters()))
        base.refresh.assert_called_once_with()

    def test_all_eligible_and_empty_study_rejected(self):
        base = self.base
        for method in (learn_text, pretrain_text):
            for texts in ([], "", ["first", "  "]):
                with self.assertRaises(ValueError):
                    method(base, texts)
        base.refresh.assert_not_called()
        report = pretrain_text(base, "ABC", budget=1000)
        self.assertGreater(report["parameters_with_gradients"], base.core.tokens.weight.numel())
        self.assertGreater(report["tensors_changed"], 1)
        self.assertLessEqual(report["changed"], 1000)
        json.dumps(report, allow_nan=False)
