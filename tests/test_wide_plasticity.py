"""CPU checks for GLU proposals on ordinary and packed regional blocks."""
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from serna.custom import CustomSerena, REGIONS, SerenaConfig
from serna.wide_plasticity import WidePatch, eligible_count, propose_wide


class WidePlasticityTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1833)
            self.model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            self.model.verifier.ready.fill_(True)
            self.system = self.model.verified_learner(64)
            self.memory = self.system.empty(1)
            self.memory.slow.normal_(0, .15)
            self.memory.fast.fill_(float("nan"))  # Never read on this path.
        self.d = self.model.config.width // len(REGIONS)
        self.g = self.model.config.skills
        self.h = self.model.config.skill_width

    def test_counts_and_only_selected_real_glu_paths_change(self):
        selected = ("language", "memory", "reasoning", "prediction")
        self.assertEqual(eligible_count(self.model, selected),
                         4*len(self.model.blocks)*self.d*self.h*self.g*3)
        patch = propose_wide(self.system, self.memory, selected)
        self.assertEqual(patch.layers, (0, 1))
        self.assertEqual(patch.neurons, len(selected)*2*2)
        self.assertEqual(set((patch.indices[:, 1] // self.g).tolist()), {0, 1, 2, 3})
        self.assertGreater(patch.size, 0)
        prior = {k: v.clone() for k, v in self.model.state_dict().items()}
        patch.apply(self.model)
        total = 0
        for key, value in self.model.state_dict().items():
            if not torch.equal(value, prior[key]):
                self.assertRegex(key, r"^blocks\.\d+\.skills\.\d+\.[02]\.weight$")
                self.assertLess(int(key.split(".")[3]), 4*self.g)
                self.assertLessEqual((value.double()-prior[key].double()).abs().max().item(), .002)
                total += (value != prior[key]).sum().item()
        self.assertEqual(patch.size, total)
        patch.undo(self.model)
        torch.testing.assert_close(self.model.state_dict(), prior, rtol=0, atol=0)

    def test_known_direction_selects_connected_neuron_and_reaches_packed_forward(self):
        r = REGIONS.index("reasoning")
        group, neuron = (r+1)*self.g-1, self.h-1
        bridge = self.system.bridge
        bridge.input_basis[r] = torch.eye(self.d)
        bridge.output_basis[r] = torch.eye(self.d).roll(1, dims=0)
        self.memory.slow.zero_()
        self.memory.slow[r, 0, 0] = 1.
        for block in self.model.blocks:
            for unit in block.skills[r*self.g:(r+1)*self.g]:
                unit[0].weight.zero_()
                unit[2].weight.zero_()
            unit = block.skills[group]
            unit[0].weight[neuron, 0] = .75
            unit[2].weight[1, neuron] = .5
        plain = propose_wide(self.system, self.memory, "reasoning", per_layer=1)
        self.model.enable_batched()
        patch = propose_wide(self.system, self.memory, "reasoning", per_layer=1)
        self.assertEqual(patch.indices.tolist(), [[0, group, neuron], [1, group, neuron]])
        self.assertEqual(patch.size, 6)
        self.assertTrue(torch.equal(plain.after, patch.after))
        block = self.model.blocks[0]
        x = torch.zeros(1, 1, len(REGIONS), self.d)
        x[0, 0, r, 0] = self.d**.5
        replay = torch.zeros(1, 1, len(REGIONS), self.g)
        replay[0, 0, r, -1] = 1.

        def read():
            return block.recruit(x, None, replay)[0][0, 0, r, 1].item()

        before = read()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with patch.preview(self.model):
                self.assertGreater(read(), before)
                self.assertGreater(block.bank_in[group, neuron, 0], .75)
                self.assertGreater(block.bank_in[group, self.h+neuron, 0], 0.)
                self.assertGreater(block.bank_out[group, 1, neuron], .5)
                raise RuntimeError("abort")
        self.assertEqual(read(), before)

    def test_bf16_and_stale_last_path_cannot_commit_partial_patch(self):
        self.model.bfloat16()
        self.model.enable_batched()
        patch = propose_wide(self.system, self.memory, ["language", "prediction"])
        self.assertEqual(patch.before.dtype, torch.bfloat16)
        self.assertGreater(patch.size, 0)
        self.assertTrue(((patch.after.double()-patch.before.double()).abs() <= .002).all())
        layer, group, neuron = patch.indices[-1].tolist()
        self.model.blocks[layer].bank_out[group, 0, neuron] = 12
        prior = {k: v.clone() for k, v in self.model.state_dict().items()}
        with self.assertRaisesRegex(ValueError, "Stale"):
            patch.apply(self.model)
        torch.testing.assert_close(self.model.state_dict(), prior, atol=0, rtol=0)

    def test_save_load_and_reject_forged_fields(self):
        patch = propose_wide(self.system, self.memory, "memory")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wide.safetensors"
            patch.save(path)
            with self.assertRaises(FileExistsError):
                patch.save(path)
            restored = WidePatch.load(path)
            restored.apply(self.model)
            patch.undo(self.model)
            fields = load_file(path)
            bad = Path(folder) / "bad.safetensors"
            for changes in (
                dict(indices=patch.indices+torch.tensor([0, 3*self.g, 0])),
                dict(indices=patch.indices*0),
                dict(indices=patch.indices+torch.tensor([0, 0, self.h])),
                dict(after=patch.after*float("nan")),
                dict(after=patch.before+1),
                dict(layout=fields["layout"].float()),
            ):
                save_file({**fields, **changes}, bad)
                with self.assertRaises(ValueError):
                    WidePatch.load(bad)

    def test_reject_protected_and_invalid_inputs_and_skip_empty_memory(self):
        for region in ("monitor", "subconscious", ("language", "language"), (), "unknown"):
            with self.assertRaises(ValueError):
                eligible_count(self.model, region)
            with self.assertRaises(ValueError):
                propose_wide(self.system, self.memory, region)
        for options in (dict(per_layer=0), dict(max_change=.1), dict(max_change=float("inf"))):
            with self.assertRaises(ValueError):
                propose_wide(self.system, self.memory, "memory", **options)
        with self.assertRaises(ValueError):
            propose_wide(self.system, self.system.empty(2), "language")
        self.memory.slow.fill_(float("nan"))
        with self.assertRaises(ValueError):
            propose_wide(self.system, self.memory, "language")
        self.memory.slow.zero_()
        patch = propose_wide(self.system, self.memory, "memory")
        self.assertEqual(patch.size, 0)
        self.assertFalse(patch.layers)
        with patch.preview(self.model):
            self.assertFalse(torch.is_grad_enabled())
