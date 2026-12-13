"""End-to-end tiny regional run, including sequestered grading and reload."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from serna.custom import CustomSerena, SerenaConfig
from serna.learner_exam import attach, examine, forecast, inputs
from serna.learner_generations import Config, train, transplant
from serna.learner_report import summarize
from serna.learner_worlds import panel
from serna.pathway_exam import _arm
from serna.uncapped_study import fingerprint, pristine
from tests.test_base import tiny_base


class BenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        tiny = replace(SerenaConfig.tiny(),width=96)
        original = CustomSerena.world_learner
        def twelve(model,vocabulary,**kw):
            return original(model,vocabulary,bits=12)
        with torch.random.fork_rng(devices=[]),patch.object(SerenaConfig,"tiny",return_value=tiny), \
                patch.object(CustomSerena,"world_learner",twelve):
            torch.random.default_generator.manual_seed(71)
            base = tiny_base(root)
            base.upgrade_writer()
            base.upgrade_plasticity()
        cls.base = base
        cls.cfg = Config(width=24,generations=2,steps=1,seeds=1,practice_n=1,exam_n=1)
        cls.folder = root/"experiment"
        cls.identity = fingerprint(base.net.writer)
        def practice_only(*args,**kwargs):
            if kwargs["exam"]:
                raise AssertionError("Opened held-out exam during training")
            return panel(*args,**kwargs)
        with patch("serna.learner_generations.panel",side_effect=practice_only):
            train(base,cls.folder,cls.cfg)
        examine(base,cls.folder)
        cls.results = summarize(cls.folder)

    def test_fair_start_and_matching(self):
        self.assertEqual(fingerprint(self.base.net.writer),self.identity)
        self.assertIsNone(self.base.net.writer.expansion)
        for row in self.results["checks"]:
            self.assertEqual(row["peak"],0.)
        for size in ("small","wide"):
            for metric in ("curve","early","slow","interference"):
                a,b = [self.results["scores"][f"{size}.{k}.1"]["novel"][metric]
                       for k in ("loop","static")]
                self.assertEqual(a,b)
        self.assertTrue(all(a["rounds"][0]["different_order"]==0 for a in self.results["acquisition"]))
        self.assertIn("triple",self.results["scores"])

    def test_snapshots_contain_only_writer_parameters(self):
        with pristine(self.base):
            net = self.base.net
            w = attach(self.base,self.folder,self.cfg,0,24,"loop",2)
            path = self.folder/"0-24-loop"/"writer-2.safetensors"
            values = load_file(path)
            self.assertEqual(values.keys(),dict(w.named_parameters()).keys())
            self.assertFalse(values.keys() & dict(w.named_buffers()).keys())
            self.assertTrue(any("expansion." in k for k in values))
            before = fingerprint(w)
            with self.assertRaisesRegex(ValueError,"checksum"):
                transplant(w,path,"0"*64)
            self.assertEqual(fingerprint(w),before)
            self.assertIs(w,self.base.core.native_writer)
            self.assertIs(w,net.writer)

    def test_unseen_feedback_and_future_answers_are_inaccessible(self):
        x,y,q,u,v = inputs(self.cfg,0)
        out = y.clone()
        out[:,8:] *= -1
        with _arm(self.base,False,True):
            first = forecast(self.base.net,self.base.table,x,y,q,u,v)
            changed = forecast(self.base.net,self.base.table,x,out,q,u,v)
            earlier = forecast(self.base.net,self.base.table,x,y,q,u,-v)
        torch.testing.assert_close(first["scores"][:,:4],changed["scores"][:,:4],atol=0,rtol=0)
        for k in ("scores","slow"):
            torch.testing.assert_close(first[k],earlier[k],atol=0,rtol=0)
