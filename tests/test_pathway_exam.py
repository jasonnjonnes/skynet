"""The connection-only test cannot use role binding, fitted shortcuts or exam answers."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna.pathway_exam import _arm, _fresh, _source, paired, sequence, summarize
from serna.transfer_panels import panel
from tests.test_base import tiny_base


class PathwayExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1882)
            cls.base = tiny_base(Path("."))
            cls.base.upgrade_writer()
            cls.base.upgrade_plasticity()
            cls.base.enable_pathways()

    def test_only_matrix_crosses_boundary(self):
        base = self.base
        net = base.net
        data = panel(7,2,exam=True,bits=net.bits)
        with _arm(base,True,False), torch.no_grad():
            links = _source(net,base.table,data.source_x[:2],data.source_y[:2])
            self.assertTrue(links.any())
            state = _fresh(net,2,links)
            clean = net.empty(2)
            self.assertIsNone(state.binding)
            self.assertIsNone(state.retrieval)
            self.assertEqual(state.experience.x.shape[1],0)
            self.assertFalse(state.native.path_trace.any())
            for name, tensor in vars(state.native).items():
                other = links if name=="pathways" else getattr(clean.native,name)
                torch.testing.assert_close(tensor,other,rtol=0,atol=0)
            for a,b in zip(state.memory.tensors(),clean.memory.tensors(),strict=True):
                self.assertTrue(torch.equal(a,b))
            state.native.pathways.zero_()
            self.assertTrue(links.any())

    def test_hiding_labels_and_disabling_fits(self):
        base = self.base
        data = panel(193,2,exam=True,bits=base.net.bits)
        seen = []
        predict = base.net.predict
        def record(*args,**kw):
            logits = predict(*args,**kw)
            seen.append(logits.clone())
            return logits
        def run(keys):
            seen.clear()
            with patch("serna.pathway_exam.panel",return_value=keys), \
                 patch("serna.skill_circuits.cooperation",side_effect=AssertionError("programmed fit")), \
                 patch.object(base.net,"predict",side_effect=record):
                report = paired(base,193,2,stripped=True)
                return list(seen),report
        first,old = run(data)
        second,new = run(replace(data,truth=-data.truth,active=data.active.roll(1,1),
                                 original_truth=-data.original_truth,families=(),conditions=()))
        self.assertTrue(first)
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        self.assertNotEqual(old["arms"]["base"]["loss"],new["arms"]["base"]["loss"])
        self.assertEqual(summarize([old])["targets"],2)
        self.assertTrue(base.core.group_paths)

    def test_no_matcher_and_no_publication(self):
        base = self.base
        bank = base.net.skills
        with patch.object(base.net,"transfer_from",side_effect=AssertionError("matcher")), \
             patch.object(base.net.writer,"remember",side_effect=AssertionError("published profile")):
            data = sequence(base,size=2,batches=2,n=2)
            results = summarize(data["panels"])
        self.assertEqual(results["targets"],4)
        self.assertEqual(set(results["arms"]),{"base","history","reset"})
        self.assertIs(base.net.skills,bank)
        self.assertIsNone(base.net.transfer)
        self.assertTrue(base.core.group_paths)
        with self.assertRaisesRegex(RuntimeError,"abort"), _arm(base,False,True):
            raise RuntimeError("abort")
        self.assertIs(base.net.skills,bank)
        self.assertTrue(base.core.group_paths)
