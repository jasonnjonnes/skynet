"""Migration tests for legacy world learners and portable neural verifiers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from serna import continual_trial as trial
from serna.neural_verifier import NeuralVerifier
from serna.verification import EditVerifier
from serna.verifier_checkpoint import load_learner, load_verifier, save_verifier
from serna.wide_world_train import save_writer
from serna.world_generations_exam import load_generation


def small_verifier(width=8):
    return NeuralVerifier(EditVerifier(),width=width)


class SmallLearner(nn.Module):
    def __init__(self):
        super().__init__()
        self.verifier = small_verifier()
        self.writer = nn.Linear(1, 2)
        self.encoder = SimpleNamespace(base=SimpleNamespace(cues=torch.ones(2)))


def snapshot(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items()}


class VerifierCheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root/"verifier.safetensors"

    def assert_weights(self, model, expected):
        self.assertEqual(model.state_dict().keys(), expected.keys())
        for key,value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]), key)

    def test_legacy_learner_keeps_only_initialized_verifier(self):
        source, net = SmallLearner(), SmallLearner()
        prior = snapshot(net.verifier)
        old = {k:v for k,v in source.state_dict().items() if not k.startswith("verifier.")}
        save_file(old, self.root/"initial-7.safetensors")
        load_generation(net, self.root, 7, "initial", 0, None)
        self.assert_weights(net.writer, source.writer.state_dict())
        self.assert_weights(net.verifier, prior)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        for invalid in ({}, {**old, "writer.extra":torch.tensor(0)}, {"writer.bias":old["writer.bias"]}):
            save_file(invalid, self.path)
            with self.assertRaises(ValueError):
                load_learner(net,self.path)

    def test_complete_learner_round_trip_and_failures_before_mutation(self):
        source, target = SmallLearner(), SmallLearner()
        source.verifier.trained_steps.fill_(25)
        source.verifier.edit.ready.fill_(True)
        save_writer(self.root, "learner-7-loop-6", source)
        valid_path = self.root/"learner-7-loop-6.safetensors"
        state = load_file(valid_path)
        before = snapshot(target)
        partial = dict(state)
        del partial["verifier.edit.ready"]
        for invalid in (partial, {**state, "verifier.trained_steps":torch.tensor([25])},
                        {**state, "verifier.trained_steps":torch.tensor(-1)},
                        {**state, "verifier.trained_steps":torch.tensor(25.)},
                        {**state, "verifier.correction.weight":torch.zeros(1,12)},
                        {**state, "verifier.correction.bias":torch.tensor([float("inf")])}):
            save_file(invalid, self.path)
            with self.assertRaises(ValueError):
                load_learner(target,self.path)
            self.assert_weights(target,before)
        load_learner(target,valid_path)
        self.assert_weights(target,state)

    def test_portable_verifier_exclusive_and_dimension_checked(self):
        source, target = small_verifier(), small_verifier()
        source.trained_steps.fill_(17)
        source.token_steps.fill_(3)
        source.edit.threshold.fill_(.42)
        save_verifier(source,self.path)
        with safe_open(self.path,framework="pt",device="cpu") as archive:
            self.assertEqual(archive.metadata()["verifier_version"],"2")
        with self.assertRaises(FileExistsError):
            save_verifier(target,self.path)
        with self.assertRaisesRegex(ValueError, "width"):
            load_verifier(small_verifier(9),self.path)
        with self.assertRaises(ValueError):
            load_verifier(target, self._invalid_version(source))
        self.assertIs(load_verifier(target,self.path,require_trained=True),target)
        self.assert_weights(target,source.state_dict())
        # Bare state dicts have no version metadata. The entire schema must still match.
        raw = self.root/"raw.safetensors"
        save_file(source.state_dict(), raw)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            load_verifier(small_verifier(7),raw)
        load_verifier(target,raw)
        self.assert_weights(target,source.state_dict())

    def test_v1_migration_keeps_complete_heads_strict(self):
        source, target = small_verifier(), small_verifier()
        source.trained_steps.fill_(43)
        state = snapshot(source)
        token = {k:v for k,v in snapshot(target).items() if k.startswith("token.")}
        target.token_steps.fill_(17)
        with torch.no_grad():
            target.token[-1].weight.fill_(1)
        legacy = {k:v for k,v in state.items() if k not in token and k != "token_steps"}
        v1 = {"verifier_version":"1","width":"8"}
        save_file(legacy, self.path, metadata=v1)
        load_verifier(target,self.path,require_trained=True)
        self.assert_weights(target, {**legacy,**token,"token_steps":torch.tensor(0)})
        before = snapshot(target)
        cases = [(legacy, {"verifier_version":"2"}), (legacy, {}),
                 ({**legacy, "token_steps":torch.tensor(0)}, v1),
                 ({**legacy, **token}, v1), ({**legacy, "token.0.bias":token["token.0.bias"]}, v1),
                 ({k:v for k,v in legacy.items() if k != "prospects.weight"}, v1),
                 ({**state, "token_steps":torch.tensor(-1)}, {"verifier_version":"2"})]
        for i,(bad,metadata) in enumerate(cases):
            path = self.root/f"invalid-{i}.safetensors"
            save_file(bad, path, metadata=metadata)
            with self.assertRaises(ValueError):
                load_verifier(target,path)
            self.assert_weights(target,before)

    def test_legacy_embedded_verifier_migrates_only_as_a_unit(self):
        source, target = SmallLearner(), SmallLearner()
        source.verifier.trained_steps.fill_(5)
        target.verifier.token_steps.fill_(19)
        with torch.no_grad():
            target.verifier.token[-1].bias.fill_(3)
        legacy = {k:v for k,v in snapshot(source).items() if not k.startswith("verifier.token")}
        save_file(legacy,self.path)
        load_learner(target,self.path)
        self.assert_weights(target,source.state_dict())
        expected = snapshot(target)
        for state,metadata in ((legacy, {"verifier_version":"2"}),
                               ({**legacy,"verifier.token_steps":torch.tensor(0)},{}),
                               ({k:v for k,v in legacy.items() if k != "writer.weight"},{}),
                               ({k:v for k,v in legacy.items() if not k.startswith("verifier.")},
                                {"verifier_version":"2"})):
            save_file(state,self.path,metadata=metadata)
            with self.assertRaises(ValueError):
                load_learner(target,self.path)
            self.assert_weights(target,expected)

    def _invalid_version(self, model):
        path = self.root/"version.safetensors"
        save_file(model.state_dict(), path, metadata={"verifier_version":"future"})
        return path

    def test_explicit_initialization_requires_a_trained_checkpoint(self):
        source, target = small_verifier(), small_verifier()
        before = snapshot(target)
        save_verifier(source,self.path)
        with self.assertRaisesRegex(ValueError, "trained"):
            load_verifier(target,self.path,require_trained=True)
        self.assert_weights(target,before)
        # Ordinary archives can legitimately have zero training steps.
        load_verifier(target,self.path)
        self.assert_weights(target,source.state_dict())

    def test_repeat_text_uses_embedded_verifier_even_if_original_export_is_gone(self):
        origin = self.root/"origin"
        origin.mkdir()
        (origin/"plan.json").write_text(json.dumps(dict(checkpoint="unused")))
        plan = dict(source=str(origin), policies="unused", seeds=[7], cycles=1, verifier="missing")
        (self.root/"plan.json").write_text(json.dumps(plan))
        saved, net = SmallLearner(), SmallLearner()
        saved.verifier.trained_steps.fill_(31)
        saved.inquiry_value = nn.Linear(1, 2)
        save_writer(self.root,"learner-7-loop-1",saved)
        system = SimpleNamespace(model=SimpleNamespace(tokens=nn.Embedding(1, 1)))
        with (patch.object(trial, "open_core", return_value=SimpleNamespace(system=system)),
              patch.object(trial, "checkpoint_tokenizer", return_value=None),
              patch.object(trial, "restore", return_value=(net,None)),
              patch.object(trial, "load_policy", return_value=nn.Linear(1, 2)),
              patch.object(trial, "WidePatch"), patch.object(trial, "PatchLedger"),
              patch("serna.continual_language.benchmark",
                    return_value={"heldout":{"arms":{}}}) as benchmark):
            trial.repeat_text(self.root)
        benchmark.assert_called_once_with(system,None,net.writer,verifier=net.verifier)
        self.assert_weights(net,saved.state_dict())
        self.assertTrue((self.root/"text-7.json").exists())
