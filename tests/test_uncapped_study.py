"""Integration checks for clean reruns and a training-only paired signal."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.group_study import compare as previous, paired_loss, restore
from serna.uncapped_study import compare, pristine, fingerprint
from tests.test_base import tiny_base
from tests.test_group_study import sample


class ResetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def make(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(418)
            base=tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
        return base

    def test_flip_loss_cancels_constant_preference_and_order(self):
        labels = torch.tensor([0,1,1,0])
        zeros = torch.zeros(4,3)
        prefer = zeros.clone()
        prefer[:,0] += 2
        same = paired_loss(zeros,labels,list(range(4)))
        bias = paired_loss(prefer,labels,list(range(4)))
        self.assertEqual(bias[1],same[1])
        self.assertGreater(bias[0],same[0])
        right = torch.nn.functional.one_hot(labels,3).float()
        right.requires_grad_(True)
        signal = paired_loss(right,labels,list(range(4)))
        for term,old in zip(signal,same):
            self.assertLess(term,old)
        order = [3,1,0,2]
        shuffled = paired_loss(right[order],labels[order],order)
        torch.testing.assert_close(signal,shuffled)
        sum(signal).backward()
        self.assertTrue((right.grad[torch.arange(4),labels]<0).all())

    def test_only_saturated_updates_regain_rate_and_sensitivity_gradients(self):
        base = self.make()
        writer = base.net.writer
        control = base.enable_group_writer()
        writer.requires_grad_(True)
        with torch.no_grad():
            for p in writer.parameters():
                p.zero_()
        bias = writer.adaptation.gates[-1].bias
        groups = torch.ones(1,6,control.groups,3)
        state = writer.empty(6,1,1)
        xy = torch.ones(6,1)

        def measure(enabled, value):
            writer.uncapped = enabled
            with torch.no_grad():
                bias[[4,12]] = value
            _,decision = writer(state,xy,xy,groups=groups)
            grad, = torch.autograd.grad(decision.strength.sum(),control.modulation)
            return decision.strength.detach(),grad[..., [4,12]]

        capped,blocked = measure(False,3.)
        open_,flow = measure(True,3.)
        self.assertTrue((capped==1).all())
        self.assertTrue((open_>1).all())
        self.assertFalse(blocked.any())
        self.assertTrue((flow>0).all())
        torch.testing.assert_close(measure(False,0.),measure(True,0.),atol=0,rtol=0)

    def test_clean_on_failure(self):
        base = self.make()
        parent = base.net.writer
        original = fingerprint(parent)
        with self.assertRaisesRegex(RuntimeError,"stop"),pristine(base):
            base.remove_plasticity_ceiling()
            base.enable_group_writer()
            base.net.writer.speech_profile.fill_(2.)
            raise RuntimeError("stop")
        self.assertIs(parent,base.net.writer)
        self.assertFalse(parent.uncapped)
        self.assertFalse(base.core.group_paths)
        self.assertIsNone(parent.group_control)
        self.assertEqual(original,fingerprint(parent))
        base._check()

    def test_matched_start_isolation_and_exact_reopen(self):
        with TemporaryDirectory() as dir_,ExitStack() as stack:
            path = Path(dir_)
            old,new = path/"old",path/"new"
            for ns in ("group_study","group_grading","uncapped_grading"):
                stack.enter_context(patch("serna."+ns+".lessons",side_effect=sample))
            previous(self.make(),old,epochs=1)
            def locked():
                for signal in ("token","paired"):
                    for arm in ("base","connected"):
                        self.assertTrue((new/signal/(arm+"-scores.json")).exists())
                return sample("exam")
            stack.enter_context(patch("serna.pathway_audit.lessons",side_effect=locked))
            base = self.make()
            prior = fingerprint(base.net.writer)
            compare(base,new,old,epochs=1)
            self.assertEqual(prior,fingerprint(base.net.writer))
            self.assertFalse(base.net.writer.uncapped or base.core.group_paths)
            for name in ("base","connected"):
                starts = []
                for signal in ("token","paired"):
                    saved = json.loads((new/signal/(name+".json")).read_text())
                    self.assertTrue(saved["uncapped"])
                    self.assertEqual(saved["signal"],signal)
                    starts.append(saved["initial_hash"])
                    model = self.make()
                    restore(model,new/signal,name)
                    self.assertTrue(model.net.writer.uncapped)
                    self.assertEqual(model.core.group_paths,name=="connected")
                    model._check()
                self.assertEqual(*starts)
            self.assertTrue((new/"comparison.json").is_file())
