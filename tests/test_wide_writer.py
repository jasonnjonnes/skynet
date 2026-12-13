"""Identity, learning and checkpoint guarantees for the wide writer."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.base import load_base
from serna.custom_io import expansion_width, save_verified_checkpoint
from serna.uncapped_study import pristine
from tests.test_base import tiny_base


class WideWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.parent = cls.root/"parent"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(319)
            base = tiny_base(cls.root)
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.sleep(seed=61)
            base.save(cls.parent)

    def test_exact_start_preserves_profiles_rng_and_adam(self):
        b = load_base(self.parent,device="cpu")
        writer = b.net.writer
        inputs = []
        for size in ((3,7,29),(6,8,12),(1,12,23)):
            state = writer.empty(*size)
            x = torch.randn(size[0],size[2])
            y = torch.randn(*size[:2]).sign()
            inputs.append((state,x,y,writer(state,x,y)))
        old = deepcopy(writer.state_dict())
        moments = {k:deepcopy(b.opt.state[p]) for k,p in writer.named_parameters() if p in b.opt.state}
        self.assertTrue(moments)
        rng = torch.get_rng_state()
        with pristine(b):
            head = b.expand_writer()
            self.assertEqual(b.status()["writer_parameters"],8612675)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertIs(b.system.optimizer.expansion,head)
            self.assertIs(b.core.native_writer.expansion,head)
            self.assertTrue(all(torch.equal(b.net.writer.state_dict()[k],v) for k,v in old.items()))
            for state,x,y,(prior,decision) in inputs:
                actual,out = b.net.writer(state,x,y)
                torch.testing.assert_close(actual.tensors(),prior.tensors(),atol=0,rtol=0)
                torch.testing.assert_close(vars(out),vars(decision),atol=0,rtol=0)
        self.assertIsNone(b.net.writer.expansion)
        b.expand_writer(32,seed=46)
        for k,p in writer.named_parameters():
            if k in moments:
                torch.testing.assert_close(b.opt.state[p],moments[k],atol=0,rtol=0)
        b._check_writer_group()

    def test_two_updates_reach_all_hidden_layers(self):
        b = load_base(self.parent,device="cpu")
        b.remove_plasticity_ceiling()
        head = b.expand_writer(48,seed=123)
        head.requires_grad_(True)
        writer = b.net.writer
        rng = torch.Generator().manual_seed(32)
        cue = torch.randn(4,29,generator=rng)
        outcome = torch.randn(4,7,generator=rng).sign()
        for i in range(2):
            b.opt.zero_grad(set_to_none=True)
            state,_ = writer(writer.empty(4,7,29),cue,outcome)
            (state.fast @ cue.mT).square().mean().backward()
            self.assertTrue(head.layers[-1].weight.grad.any())
            for j in (0,2,4):
                grad = head.layers[j].weight.grad
                self.assertTrue(grad.isfinite().all())
                self.assertEqual(bool(grad.any()),bool(i))
            b.opt.step()
        # Mixing between outputs must stay within a single device.
        single,_ = writer(writer.empty(1,7,29),cue[:1],outcome[:1])
        batch,_ = writer(writer.empty(4,7,29),cue,outcome)
        torch.testing.assert_close(single.fast,batch.fast[:1])

    def test_reopen_after_sleep_with_and_without_group_connections(self):
        for connected in (False,True):
            b = load_base(self.parent,device="cpu")
            if connected:
                b.remove_plasticity_ceiling()
                b.enable_group_writer()
            head = b.expand_writer(32,seed=72)
            b.sleep(seed=51)
            self.assertTrue(head.layers[-1].weight.any())
            location = self.root/("connected" if connected else "plain")
            b.save(location)
            restored = load_base(location,device="cpu")
            self.assertEqual(restored.status()["expansion_width"],32)
            self.assertEqual(restored.status()["expansion_seed"],72)
            self.assertEqual(restored.core.group_paths,connected)
            self.assertEqual(restored.net.writer.uncapped,connected)
            torch.testing.assert_close(restored.net.writer.state_dict(),b.net.writer.state_dict(),atol=0,rtol=0)
            torch.testing.assert_close(restored.opt.state_dict(),b.opt.state_dict(),atol=0,rtol=0)
            restored._check_writer_group()

    def test_delayed_speech_feedback_reaches_shared_expansion(self):
        b = load_base(self.parent,device="cpu")
        b.enable_group_writer()
        head = b.expand_writer(32,seed=784)
        result = b.speech_sleep(["sea is blue sky is green sea sky"],length=8,batch=1)
        self.assertGreater(result["writer_targets"],0)
        self.assertTrue(head.layers[-1].weight.any())
        self.assertFalse(any(p.requires_grad for p in b.core.parameters()))
        b._check()

    def test_reject_invalid_modes_without_partial_changes(self):
        b = load_base(self.parent,device="cpu")
        for width,seed in ((False,731),(-12,2),(0,123),(16,False),(16,2**64)):
            with self.assertRaises(ValueError):
                b.expand_writer(width,seed=seed)
        self.assertIsNone(b.net.writer.expansion)
        b.expand_writer(16)
        for operation in (b.expand_writer,b.enable_transfer,b.enable_group_writer):
            with self.assertRaises(ValueError):
                operation()
        b._check()
        for item in ("expansion_seed","expansion_width","expansion_version"):
            with self.assertRaises(ValueError):
                expansion_width({k:v for k,v in b.metadata.items() if k!=item})
        bad = dict(b.metadata,expansion_width=10)
        with self.assertRaisesRegex(ValueError,"expansion"):
            save_verified_checkpoint(b.core,self.root/"bad",bad)
