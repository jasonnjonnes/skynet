"""Exact continuation of the regional stream across one disk boundary."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from serna.continuous_resume import resume
from serna.continuous_run import ARMS, BUDGETS, SEEDS, experience, snapshot
from serna.learner_generations import Config, branch
from serna.pathway_exam import _arm
from serna.uncapped_study import fingerprint, pristine, save
from tests.test_base import tiny_base


class StreamResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(919)
            cls.base = tiny_base(cls.root)
            cls.base.upgrade_writer()
            cls.base.upgrade_plasticity()
            # Two identical skills count as one behavior when building retrieval hypotheses.
            skill = torch.randn(1,7,29)
            for name in ("first","second"):
                cls.base.net.skills.library.store("skill",name,torch.ones(7),skill)
            cls.base.net.skills.library.store("memory","event",torch.ones(7),torch.randn_like(skill))
            cls.worlds = [tuple(torch.randint(2,(2,n,7)).float()*2-1 for n in (16,16,32))
                          for _ in range(3)]

    def make(self,arm,isolated):
        root = self.root/self._testMethodName/arm
        root.mkdir(parents=True)
        cfg = dict(index=0,arm=arm,width=16,isolated=isolated)
        save(root/"plan.json",dict(parent=self.base.identity,seeds=SEEDS,arms=ARMS,
                                    lanes=2,width=16,budgets=BUDGETS,isolated=isolated))
        base = self.base
        with pristine(base):
            writer = branch(base,16,Config(),0)
            initial = fingerprint(writer)
            writer.requires_grad_(arm!="fixed")
            opt = None if arm=="fixed" else torch.optim.AdamW(writer.parameters(),lr=.0007,weight_decay=0.)
            with _arm(base,False,isolated):
                state = base.net.empty(2)
                records = []
                for w in self.worlds[:2]:
                    state,_,info = experience(base.net,base.table,state,*w,opt)
                    records.append(info)
                save(root/f"0-{arm}.json",dict(**cfg,initial=initial,final=fingerprint(writer),history=records))
                snapshot(root/f"0-{arm}-stream.safetensors",base,state,opt,cfg)
                expected = self.advance(state,opt)
        return root,expected

    def advance(self,state,opt):
        s,answers,history = experience(self.base.net,self.base.table,state,*self.worlds[-1],opt)
        return asdict(s),answers,history,fingerprint(self.base.net.writer),opt.state_dict() if opt else None

    def test_resume_all_state_exactly(self):
        original = fingerprint(self.base.net.writer)
        for arm,isolated in (("related",False),("fixed",True)):
            root,expected = self.make(arm,isolated)
            with resume(self.base,root,arm=arm) as (state,opt):
                self.assertEqual(state.events,10)
                self.assertEqual(state.experience.x.size(1),32)
                actual = self.advance(state,opt)
                self.assertEqual(actual[3],expected[3])
                for i in (0,1,2,4):
                    torch.testing.assert_close(actual[i],expected[i],rtol=0,atol=0)
            self.assertEqual(original,fingerprint(self.base.net.writer))
            self.base._check()

    def test_bad_parent_lanes_and_final_writer(self):
        root,_ = self.make("related",False)
        original = fingerprint(self.base.net.writer)
        for file,key,bad in (("plan","parent","wrong"),("plan","lanes",3),("0-related","final","wrong")):
            path = root/(file+".json")
            raw = path.read_text()
            path.write_text(json.dumps(dict(json.loads(raw),**{key:bad})))
            with self.assertRaises(ValueError),resume(self.base,root):
                self.fail("Damaged run accepted")
            path.write_text(raw)
            self.assertEqual(original,fingerprint(self.base.net.writer))
