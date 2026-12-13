"""Causal sleep replay on a tiny real CPU model."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.base import SerenaBase
from serna.base_speech_sleep import _record, _unroll
from serna.custom import CustomSerena, SerenaConfig
from serna.neural_verifier import NeuralVerifier
from serna.verifier_speech import teach


class Letters:
    def token_to_id(self, token):
        return 1

    def encode(self, text, **options):
        return SimpleNamespace(ids=list(text.encode("ascii")))


class SpeechSleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(8123)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            system = core.verified_learner(128)
            net = SimpleNamespace(writer=core.native_writer,
                                  verifier=NeuralVerifier(core.verifier, width=32).eval().requires_grad_(False))
        self.base = SimpleNamespace(core=core, system=system, net=net, tokenizer=Letters())

    def snapshot(self):
        return {prefix + name: value.clone()
                for prefix, model in (("core.", self.base.core), ("advisor.", self.base.net.verifier))
                for name, value in model.state_dict().items()}

    def test_shared_writer_and_token_head_learn_from_distinct_targets(self):
        before = self.snapshot()
        report = SerenaBase.speech_sleep(self.base, ["ABCDEFGH", "JKLM", "a"], length=4, batch=2)
        self.assertEqual(report["tokens"], 13)
        self.assertEqual(report["writer_targets"], 6)
        self.assertEqual(report["verifier_targets"], 13)
        self.assertGreater(report["writer_grad_norm"], 0)
        self.assertGreater(report["writer_changed"], 0)
        self.assertGreater(report["token_head_changed"], 0)
        self.assertGreater(report["verifier_steps"], 0)
        diffs = {key for key, p in self.snapshot().items() if not torch.equal(p, before[key])}
        self.assertTrue(any(key.startswith("core.native_writer.commit.") for key in diffs))
        self.assertTrue(any(key.startswith("core.native_writer.plasticity.") for key in diffs))
        self.assertTrue(all(key.startswith(("core.native_writer.", "advisor.token.", "advisor.token_steps"))
                            for key in diffs))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.base.core.parameters()))

    def test_future_words_cannot_change_the_replayed_write(self):
        def record(text):
            pairs = []
            _, trace = _record(self.base, torch.tensor([1, *text.encode("ascii")]), 2, pairs)
            self.assertEqual(len(pairs), 4)
            return _unroll(self.base.system, [trace])
        a = record("ABCD")
        b = record("ABEF")
        c = record("ZBCD")
        self.assertTrue(torch.equal(a.fast, b.fast))
        self.assertTrue(torch.equal(a.slow, b.slow))
        self.assertFalse(torch.equal(a.fast, c.fast))

    def test_failure_restores_both_shared_modules_and_training_flags(self):
        before = self.snapshot()

        def fail(*args):
            teach(*args)
            raise RuntimeError("failed after calibration")

        with patch("serna.base_speech_sleep.teach", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "failed after calibration"):
                SerenaBase.speech_sleep(self.base, "HELLO")
        for key, value in self.snapshot().items():
            self.assertTrue(torch.equal(value, before[key]), key)
        self.assertFalse(any(p.requires_grad for p in self.base.core.parameters()))
        self.assertFalse(any(p.requires_grad for p in self.base.net.verifier.parameters()))

    def test_singletons_do_not_manufacture_future_targets(self):
        with self.assertRaisesRegex(ValueError, "delayed writer credit"):
            SerenaBase.speech_sleep(self.base, ["A", "B", "C"])
