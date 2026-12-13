"""The integrated writer and judge are explicit, protected checkpoint members."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import load_file, save_file

from serna.custom import CustomSerena, Event, SerenaConfig
from serna.custom_io import VERIFIER_VERSION, initialize, load_checkpoint, save_verified_checkpoint


class VerifiedCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "integrated"
        self.base = self.root / "base"

    def check_modules(self, model):
        for module in (model.native_writer, model.verifier):
            self.assertFalse(module.training)
            for param in module.parameters():
                self.assertFalse(param.requires_grad)
                self.assertEqual(param.dtype, torch.float32)
                self.assertEqual(param.device, model.tokens.weight.device)

    def test_optional_attach_preserves_core_and_upgrades_a_copy(self):
        initialize(self.base, size="tiny", seed=318)
        model, metadata = load_checkpoint(self.base, "cpu")
        self.assertNotIn("verifier_version", metadata)
        self.assertFalse(hasattr(model, "native_writer") or hasattr(model, "verifier"))
        ids = torch.tensor([[1, 4, 8]])
        event = torch.tensor([Event.SPEECH])

        @torch.no_grad()
        def observe(m):
            return m.eval().observe(ids, event, m.initial_state(1)).hidden

        original = observe(model)
        rng = torch.random.get_rng_state()
        model.attach_verifier()
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.check_modules(model)
        writer, verifier = model.native_writer, model.verifier
        # Give each newly attached module an identifiable value.
        with torch.no_grad():
            next(writer.parameters()).fill_(.1875)
            next(verifier.parameters()).fill_(-.3125)
            verifier.ready.fill_(True)
            verifier.threshold.fill_(.76)
        model.attach_verifier()
        self.assertIs(writer, model.native_writer)
        self.assertIs(verifier, model.verifier)
        self.assertTrue(torch.equal(original, observe(model)))
        model.enable_batched()
        result = save_verified_checkpoint(model, self.out, {**metadata, "experiment": "held-out"})
        self.assertNotIn("verifier_version", metadata)
        copy, saved = load_checkpoint(self.out, "cpu")
        self.assertEqual(saved["verifier_version"], VERIFIER_VERSION)
        self.assertEqual(saved["experiment"], "held-out")
        self.assertEqual(saved["parameters"], sum(p.numel() for p in model.parameters()))
        self.assertGreater(result["weight_shards"], 0)
        self.assertEqual(copy.tokens.weight.dtype, torch.bfloat16)
        self.check_modules(copy)
        self.assertTrue(torch.equal(original, observe(copy)))
        restored = copy.state_dict()
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, restored[name]), name)
        with self.assertRaisesRegex(ValueError, "already exists"):
            save_verified_checkpoint(model, self.base, metadata)
        untouched, _ = load_checkpoint(self.base, "cpu")
        self.assertFalse(hasattr(untouched, "verifier"))

    def test_missing_or_bad_modules_never_produce_an_upgrade(self):
        model = CustomSerena(SerenaConfig.tiny())
        with self.assertRaisesRegex(ValueError, "complete regional"):
            save_verified_checkpoint(model, self.out, {})
        model.attach_verifier()
        with self.assertRaisesRegex(ValueError, "trained and ready"):
            save_verified_checkpoint(model, self.out, {})
        model.verifier.ready.fill_(True)
        with torch.no_grad():
            next(model.verifier.parameters()).fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite FP32"):
            save_verified_checkpoint(model, self.out, {})
        self.assertFalse(self.out.exists())

    def test_version_cannot_invent_weights_or_silently_load_partial_files(self):
        initialize(self.base, size="tiny", seed=301)
        config = self.base / "config.json"
        original = json.loads(config.read_text())
        for version in (VERIFIER_VERSION, 2, True, None):
            config.write_text(json.dumps({**original, "verifier_version": version}))
            with self.assertRaises(ValueError):
                load_checkpoint(self.base, "cpu")

        model = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        model.verifier.ready.fill_(True)
        save_verified_checkpoint(model, self.out, {})
        shard = self.out / "model-001.safetensors"
        state = {k: v.clone() for k, v in load_file(shard).items()}
        key = next(k for k in state if k.startswith("verifier.net."))
        state[key] = state[key].half()
        save_file(state, shard)
        with self.assertRaisesRegex(ValueError, "finite FP32"):
            load_checkpoint(self.out, "cpu")
        del state[key]
        save_file(state, shard)
        with self.assertRaisesRegex(ValueError, "Unexpected tensor keys"):
            load_checkpoint(self.out, "cpu")
