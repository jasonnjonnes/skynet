"""Classroom sequencing, restoration and isolation tests on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.language_school import snapshot, restore
from serna.language_school_course import School, encode, scripted
from serna.language_school_data import lessons


class Corpus:
    def __init__(self,*args):
        pass

    def get(self,source,index):
        return f"New reading from {source} {index}.", " Complete.", ""

    def exam(self,split,n):
        return []


class Tokenizer:
    def token_to_id(self,s):
        return {"<bos>":1,"<eos>":2,"<unk>":3}[s]

    def encode(self,text,**kwargs):
        return SimpleNamespace(ids=list(text.encode()))


def classroom():
    with patch("serna.language_school_course.Corpus",Corpus):
        return School(Tokenizer(),Path("."),Path("."))


class CourseTest(unittest.TestCase):
    def test_snapshot_roundtrips_native_weights_and_delayed_writer(self):
        from tests.test_base import tiny_base
        from serna.base import load_base
        from serna.learner_generations import Config, branch
        from serna.language_school_writer import Classroom
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(233)
            root = Path(tmp)
            base = tiny_base(root)
            base.sleep(updates=1,seed=7)
            base.upgrade_writer()
            base.upgrade_plasticity()
            branch(base,32,Config(),0)
            student = Classroom(base)
            _,a = student.lesson(torch.tensor([1,4,6,5,8]),3,4,0)
            _,b = student.lesson(torch.tensor([1,3,6,7,8]),3,4,1)
            student.sleep(a,b)
            progress = dict(parent=base.identity,step=2,tokens=8)
            school = classroom()
            folder = root/"saved"
            saved = snapshot(folder,student,school,progress)
            fresh = load_base(folder/"base",device="cpu")
            self.assertEqual(fresh.identity,saved)
            other = Classroom(fresh)
            self.assertEqual(restore(folder,other,school),progress)
            torch.testing.assert_close(base.core.state_dict(),fresh.core.state_dict(),rtol=0,atol=0)
            torch.testing.assert_close(base.net.verifier.state_dict(),fresh.net.verifier.state_dict(),
                                       rtol=0,atol=0)
            torch.testing.assert_close(student.optimizer.state_dict(),other.optimizer.state_dict(),
                                       rtol=0,atol=0)

    def test_teacher_reason_is_separate_from_the_answer(self):
        ex = scripted(lessons("train",81,1)[0])
        ids,start,stop = encode(Tokenizer(),ex,"cpu")
        self.assertEqual(bytes(ids[1:start].tolist()).decode(),ex.prompt)
        self.assertEqual(bytes(ids[start:stop].tolist()).decode(),ex.continuation)
        self.assertEqual(bytes(ids[stop:-1].tolist()).decode(),"\n"+ex.explanation)
        self.assertEqual(int(ids[-1]),2)

    def test_schedule_and_delayed_retry_survive_checkpoint(self):
        a,b = classroom(),classroom()
        example,review = a.next(0,0)
        self.assertFalse(review)
        a.respond(0,example,False,False)
        for step in range(1,16):
            self.assertFalse(a.next(step,0)[1])
        b.restore(a.state())
        for step in range(16,300):
            current = a.next(step,step/300)
            self.assertEqual(current,b.next(step,step/300))
            if step==19:
                self.assertEqual(current,(example,True))
            self.assertNotIn(current[0].prompt,a.forbidden)
        self.assertEqual(a.state(),b.state())
        self.assertEqual(set(a.cursor),{"squad","ropes","prose","dialogue"}|
                         {"generated_"+key for key in a.by_topic})

    def test_checkpoint_verifies_optimizer_and_parent(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"first"
            p = torch.nn.Parameter(torch.tensor([.1,.4]))
            opt = torch.optim.AdamW([p],lr=.001)
            p.sum().backward()
            opt.step()
            base = SimpleNamespace(identity="new",metadata={},save=lambda p:"new",refresh=lambda:None)
            student = SimpleNamespace(base=base,optimizer=opt,reset=lambda:None)
            course = classroom()
            progress = dict(parent="old",step=16,tokens=1050)
            snapshot(path,student,course,progress)
            opt.state.clear()
            self.assertEqual(restore(path,student,course),progress)
            self.assertEqual(int(opt.state[p]["step"]),1)
            base.identity = "other"
            with self.assertRaises(ValueError):
                restore(path,student,course)
            base.identity = "new"
            with (path/"optimizer.safetensors").open("ab") as f:
                f.write(b"damage")
            with self.assertRaises(ValueError):
                restore(path,student,course)
