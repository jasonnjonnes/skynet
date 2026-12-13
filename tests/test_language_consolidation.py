"""Core-only language learning with private tiny-model inputs."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.continual_language import SOURCES
from serna.core_consolidation import CorePatch
from serna.custom import CustomSerena, SerenaConfig
from serna.language import _logits
from serna.language_consolidation import _cache, _tail, study
from serna.neural_verifier import NeuralVerifier


class _Text:
    def token_to_id(self, name):
        return 1

    def encode(self, text, **options):
        return SimpleNamespace(ids=list(text.encode("ascii")))

    def get_vocab_size(self):
        return 128


def _id(text):
    return sha256(text.casefold().encode()).hexdigest()


class CoreLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(591)
            self.model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            self.model.verifier.ready.fill_(True)
            self.model.enable_batched()
            self.system = self.model.verified_learner(128)
            self.verifier = NeuralVerifier(self.model.verifier, width=24).eval()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.manifest = dict(train=[_id("a00A_gapb00B")],test=[_id("c00C")])
        self.documents()

    def documents(self, suffix="C"):
        for i,src in enumerate(SOURCES):
            folder = self.data/src
            folder.mkdir(exist_ok=True)
            train = [f"a{i}{k}A_gapb{i}{k}B" for k in range(5)]
            test = [f"guard-{k}" for k in range(64)]+[f"c{i}{k}{suffix}" for k in range(5)]
            (folder/"train.txt").write_text("\n".join(train))
            (folder/"validation.txt").write_text("\n".join(test))

    def trial(self, name):
        return study(self.system, _Text(), self.model.native_writer, self.verifier,
                     self.data/name, calibration_manifest=self.manifest, data=self.data,
                     steps=4, documents=4, length=4, skip=0, batch=3, per_region=8)

    def test_actual_core_patch_and_full_reset(self):
        from serna.language_consolidation import language_overlay
        original = {k:v.clone() for k,v in self.model.state_dict().items()}
        report = self.trial("run")
        with self.assertRaisesRegex(ValueError,"parent"):
            with language_overlay(self.system,self.data/"run","wrong"):
                self.fail("Loaded against an unrelated parent")
        with language_overlay(self.system,self.data/"run",None) as core:
            self.assertIs(core,self.model)
            self.assertFalse(torch.equal(original["blocks.1.output.weight"],core.blocks[-1].output.weight))
        self.assertTrue(torch.equal(original["blocks.1.output.weight"],self.model.blocks[-1].output.weight))
        self.assertEqual(json.loads((self.data/"run/results.json").read_text()),report)
        self.assertEqual(report["support_tokens"],16)
        self.assertEqual(report["verifier"]["tokens"],16)
        self.assertTrue(report["restored"])
        self.assertEqual(report["calibration_excluded"],2)
        self.assertTrue(set(report["support_documents"]).isdisjoint(self.manifest["train"]))
        self.assertTrue(set(report["heldout_documents"]).isdisjoint(self.manifest["test"]))
        self.assertTrue(set(report["support_documents"]).isdisjoint(report["heldout_documents"]))
        panel = report["heldout"]["arms"]
        self.assertEqual(set(panel),{"base","writer","replay","guided"})
        self.assertTrue(all(arm["tokens"]==16 for arm in panel.values()))
        for name,info in report["patches"].items():
            proposal = CorePatch.load(self.data/"run"/info["file"])
            self.assertGreater(proposal.size,0)
            self.assertLessEqual(proposal.size,32)
            self.assertEqual(proposal.size,info["weights"])
            with proposal.preview(self.model):
                self.assertFalse(torch.equal(original["blocks.1.output.weight"],
                                             self.model.blocks[-1].output.weight))
                # Plain model path, independent of the cached prefix or adapter.
                rows = torch.tensor([[1,*s] for s in (b"c01C",b"c10C",b"c02C",b"c11C")])
                logits = torch.cat([_logits(self.model, group[:,:-1],128) for group in rows.split(3)])
                loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),rows[:,1:].flatten())
                self.assertAlmostEqual(float(loss),panel[name]["nll"],places=5)
        self.assertFalse(any(p.grad is not None or p.requires_grad for p in self.model.parameters()))
        torch.testing.assert_close(original,self.model.state_dict(),rtol=0,atol=0)
        with self.assertRaises(FileExistsError):
            self.trial("run")

    def test_replacing_exam_answers_cannot_change_patch(self):
        first = self.trial("one")
        self.documents("W")
        second = self.trial("two")
        self.assertNotEqual(first["heldout"]["sha256"],second["heldout"]["sha256"])
        self.assertEqual(first["patches"],second["patches"])
        self.assertEqual(first["verifier"],second["verifier"])
        self.assertNotEqual(first["patches"]["guided"]["sha256"],
                            first["patches"]["replay"]["sha256"])

    def test_cache_matches_full_pass_and_exceptions_restore_core(self):
        rows = torch.tensor([[1,*s] for s in (b"c01C",b"c10C")])
        inputs, = _cache(self.system,rows,2)
        torch.testing.assert_close(_tail(self.system,inputs),_logits(self.model,rows[:,:-1],128))
        original = self.model.blocks[-1].output.weight.clone()
        def fail_after_edit(system, data):
            if not torch.equal(self.model.blocks[-1].output.weight,original):
                raise RuntimeError("interrupted")
            return _tail(system,data)
        with patch("serna.language_consolidation._tail",side_effect=fail_after_edit):
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                self.trial("failed")
        self.assertTrue(torch.equal(original,self.model.blocks[-1].output.weight))
        self.assertFalse((self.data/"failed"/"results.json").exists())
