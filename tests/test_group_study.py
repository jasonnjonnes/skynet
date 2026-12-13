"""Small end-to-end checks of practice, the group input and exam isolation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.group_study import compare, restore
from serna.group_grading import _score
from serna.pathway_lessons import Lesson, Pair, Example
from tests.test_base import tiny_base


def sample(split):
    colors = Pair(Example("sky is"," blue"),Example("sea is"," green"))
    item = Lesson("plumbing test", "sky is blue sea is green", (colors,))
    if split=="exam":
        return (item, item._replace(domain="other trial"))
    return (item,)


class GroupStudyTests(unittest.TestCase):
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

    def test_train_export_ablate_restore(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"results"
            base = self.make()
            # Grade only after both artifacts exist.
            def sealed(split):
                self.assertTrue((path/"connected.json").exists() and (path/"base.json").exists())
                return sample(split)
            with patch("serna.group_study.lessons",side_effect=sample), \
                    patch("serna.group_grading.lessons",side_effect=sealed):
                compare(base,path,epochs=2)
            base._check()
            for name in ("base","connected"):
                clean = self.make()
                restore(clean,path,name)
                self.assertEqual(clean.core.group_paths,name=="connected")
                report = json.loads((path/(name+".json")).read_text())
                self.assertTrue(report["history"][0]["grad"]["shared"]>0)
                if name=="connected":
                    torch.testing.assert_close(base.net.writer.state_dict(),
                                               clean.net.writer.state_dict(),atol=0,rtol=0)
                    self.assertTrue(report["history"][0]["grad"]["edges"]>0)
                    self.assertTrue(report["history"][0]["grad"]["modulation"]>0)
            for name in ("initial","base","connected","without_group_input","without_edges"):
                self.assertEqual(json.loads((path/(name+"-scores.json")).read_text())
                                 ["summary"]["studied"]["n"],4)
            with self.assertRaises(ValueError):
                clean = self.make()
                clean.identity = "other"
                restore(clean,path,"base")

    def test_exam_labels_never_reach_model(self):
        base = self.make()
        lesson = sample("exam")[0]
        a,b = lesson.pairs[0]
        swapped = lesson._replace(pairs=(Pair(a._replace(answer=b.answer),
                                             b._replace(answer=a.answer)),))
        x = _score(base,lesson,None)
        y = _score(base,swapped,None)
        self.assertEqual(x["pred"],y["pred"])
        self.assertEqual(x["margin"],[-v for v in y["margin"]])

    def test_world_keeps_group_identity_and_time(self):
        base = self.make()
        net = base.net
        control = base.enable_group_writer()
        x = torch.ones(1,3,net.bits)
        x[:,1,0] = -1
        with torch.no_grad():
            control.edges.normal_(std=.02)
            control.modulation.normal_(std=.03)
        def observe(events):
            captured = []
            hook = net.writer.register_forward_pre_hook(
                lambda _,args,kwargs: captured.append(kwargs["groups"].clone()),with_kwargs=True)
            try:
                net.observe(net.empty(1),x,events,base.table)
            finally:
                hook.remove()
            return captured
        events = -x
        first = observe(events)
        events[:,2] = -events[:,2]
        second = observe(events)
        self.assertEqual(first[0].shape,(1,6,base.core.config.skills,3))
        self.assertTrue(first[0][...,2].any())
        torch.testing.assert_close(first[:2],second[:2])
        self.assertFalse(torch.equal(first[-1],second[-1]))
