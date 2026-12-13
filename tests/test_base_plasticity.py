"""Bounded-coordinate tests on the tiny regional core, with real packed GLUs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.base_plasticity import FullCoreEditor, SparseCoreEdit
from serna.custom import CustomSerena, REGIONS, SerenaConfig


class BasePlasticityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(335)
            self.core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
        self.editor = FullCoreEditor(self.core)

    def test_every_parameter_is_editable_including_all_six_banks(self):
        self.core.enable_batched()
        params = dict(self.core.named_parameters())
        coverage = self.editor.coverage()
        self.assertEqual(coverage["trainable"],0)
        self.assertEqual(coverage["packed_blocks"],len(self.core.blocks))
        self.assertEqual(coverage["tensors"],len(params))
        self.assertEqual(coverage["total"],coverage["editable"])
        for key in ("by_region","by_component"):
            self.assertEqual(sum(coverage[key].values()),coverage["editable"])
        for name in REGIONS:
            self.assertGreater(coverage["by_region"][name],0)
        for name in ("tokens","blocks","reasoner","monitor","consolidate","verifier","native_writer"):
            self.assertGreater(coverage["by_component"][name],0)
        originals = {k:t.clone() for k,t in self.core.state_dict().items()}
        updates = {k:([p.numel()-1],.001) for k,p in params.items()}
        patch = self.editor.propose(updates)
        self.assertEqual(patch.size,len(params))
        patch.apply(self.core)
        for k,p in params.items():
            self.assertEqual(int((p!=originals[k]).sum()),1,k)
        patch.undo(self.core)
        torch.testing.assert_close(originals,self.core.state_dict(),rtol=0,atol=0)

    def test_packed_bank_edit_changes_forward_and_reopens_from_disk(self):
        block = self.core.blocks[0]
        group = len(block.skills)-1
        before = block.skills[group][2].weight
        block.skills[group][0].weight.zero_()
        block.skills[group][0].weight[0,0] = .75
        patch = self.editor.propose({f"blocks.0.skills.{group}.2.weight":([0],.001),
                                     "monitor.0.bias":([0,2],[.001,-.002])})
        self.core.enable_batched()
        self.assertIs(before,block.skills[group][2].weight)
        self.assertEqual(before.data_ptr(),block.bank_out[group].data_ptr())
        x = torch.ones(1,1,len(REGIONS),self.core.config.width//len(REGIONS))
        replay = torch.zeros(1,1,len(REGIONS),self.core.config.skills)
        replay[..., -1,-1] = 1.
        def score():
            return block.recruit(x,None,replay)[0][0,0,-1,0].item()
        initial = score()
        with TemporaryDirectory() as folder:
            path = Path(folder)/"update.safetensors"
            patch.save(path)
            with self.assertRaises(FileExistsError):
                patch.save(path)
            loaded = SparseCoreEdit.load(path)
        self.assertEqual(loaded.size,3)
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            with loaded.preview(self.core):
                self.assertGreater(score(),initial)
                raise RuntimeError("interrupted")
        self.assertEqual(score(),initial)
        patch.apply(self.core)
        self.assertGreater(score(),initial)
        loaded.undo(self.core)
        self.assertEqual(score(),initial)

    def test_every_target_is_checked_before_any_write(self):
        params = dict(self.core.named_parameters())
        patch = self.editor.propose({"tokens.weight":([5],.001),"predictor.2.bias":([1],.0005)})
        original = self.core.tokens.weight.clone()
        params["predictor.2.bias"][1] += .01
        with self.assertRaisesRegex(ValueError,"Stale"):
            patch.apply(self.core)
        self.assertTrue(torch.equal(original,self.core.tokens.weight))
        for name,ids,values in (("verifier.ready",[0],.001),("bad",[0],.001),
                               ("tokens.weight",[-1],.001),("tokens.weight",[.5],.001),
                               ("tokens.weight",[0,0],.001),("tokens.weight",[0],[.1,.2]),
                               ("tokens.weight",[0],float("nan"))):
            with self.assertRaises(ValueError):
                self.editor.propose({name:(ids,values)})
        self.core.enable_batched()
        self.core.blocks[0].bank_out = self.core.blocks[0].bank_out.clone()
        with self.assertRaisesRegex(ValueError,"no longer shares"):
            self.editor.coverage()

    def test_bf16_rounding_and_clipping(self):
        p = self.core.tokens.weight
        p.data = p.data.bfloat16()
        p[0,0],p[0,1] = 1.,0.
        patch = self.editor.propose({"tokens.weight":([0,1],[.50,-.50])})
        self.assertEqual(patch.size,1)
        with patch.preview(self.core):
            self.assertEqual(p[0,0].item(),1.)
            self.assertLess(p[0,1].item(),0.)
            self.assertGreaterEqual(p[0,1].item(),-.002)
        # Every coordinate is addressable even when its ULP exceeds the
        # default proposal bound.
        patch = self.editor.propose({"tokens.weight":([0],.02)},max_change=.01)
        self.assertEqual(patch.size,1)

    def test_full_gradients_include_packed_views_and_restore_flags(self):
        self.core.enable_batched()
        self.core.monitor[0].train()
        target = self.core.blocks[0].skills[-1][2].weight
        initial = target.clone()
        block = self.core.blocks[0]
        with self.assertRaisesRegex(RuntimeError,"stop"):
            with self.editor.gradients() as model:
                self.assertTrue(model.training)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                self.assertEqual(block.plastic_indices,tuple(range(len(block.skills))))
                x = torch.ones(1,1,len(REGIONS),model.config.width//len(REGIONS))
                replay = torch.ones(1,1,len(REGIONS),model.config.skills)
                output = block.recruit(x,None,replay)[0]
                optimizer = torch.optim.SGD(model.parameters(),lr=.01)
                output.sum().backward()
                self.assertTrue(target.grad.count_nonzero())
                optimizer.step()
                raise RuntimeError("stop")
        self.assertFalse(torch.equal(initial,target))
        self.assertTrue(torch.equal(target,block.bank_out[-1]))
        self.assertFalse(self.core.training)
        self.assertTrue(self.core.monitor[0].training)
        self.assertFalse(any(p.requires_grad for p in self.core.parameters()))
        self.assertFalse(block.plastic_indices)

    def test_restricted_gradient_selection_and_global_budget(self):
        self.core.enable_batched()
        block = self.core.blocks[0]
        with self.editor.gradients(["blocks.0.skills.3.2.weight","monitor.2.bias"]):
            p = block.skills[3][2].weight
            self.assertEqual(block.plastic_indices,(3,))
            self.assertTrue(p.requires_grad)
            self.assertFalse(block.skills[3][0].weight.requires_grad)
            y = p[0,0]*3.-p[0,1]+self.core.monitor[2].bias.sum()*2.
            y.backward()
            patch = self.editor.propose_from_gradients(lr=.001,budget=2)
        self.assertEqual(patch.size,2)
        self.assertEqual({row.name for row in patch.changes},{"blocks.0.skills.3.2.weight","monitor.2.bias"})
        prior = p.clone()
        with patch.preview(self.core):
            self.assertLess(p[0,0],prior[0,0])
            self.assertEqual(p[0,1],prior[0,1])
        self.core.zero_grad(set_to_none=True)
        with self.assertRaisesRegex(ValueError,"No gradients"):
            self.editor.propose_from_gradients(lr=.001,budget=1)
