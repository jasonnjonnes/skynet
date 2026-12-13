from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from safetensors.torch import load_file
import torch
from torch import nn

from serna.circuit_baselines import fit
from serna.circuit_panels import pack, unpack
from serna.continual_exam import Exam, _trial
from serna.custom import CustomSerena, SerenaConfig
from serna.world_value import ReadingValue


class Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SimpleNamespace(system=SimpleNamespace(model=nn.Sequential(nn.Identity())))
        self.calls = []

    def empty(self, n):
        assert not torch.is_grad_enabled()
        assert not self.training and not self.encoder.system.model.training
        return SimpleNamespace(seen=0, context=torch.zeros(n, 8),
                               memory=SimpleNamespace(slow=torch.zeros(n, 12, 1)))

    def observe(self, state, x, y, table):
        self.calls.append((state.seen, pack(x), pack(y)))
        state.seen += x.size(1)
        state.memory.slow = y[:, -1, :, None].clone()
        return state, None

    def cues(self, q, table, context):
        assert not context.count_nonzero()
        return torch.ones(*q.shape[:2], 1)

    def predict(self, state, q, table):
        return state.memory.slow.transpose(1, 2).expand_as(q)

    def options(self, state, candidates, table):
        t = state.seen-4
        k = candidates.size(1)
        assert k == 16-t
        # Each row asks to stop at a different prefix, then resumes.
        stop = torch.arange(len(candidates)) % 5 == t
        gain = torch.arange(k).float()[None] + torch.where(stop[:, None], -30., 1.)
        return torch.nn.functional.pad(gain, (0, 1)), gain


class ContinualExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.plan = dict(seeds=[7], cycles=2, arms=["loop","matched"], worlds=1, offset=96000)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_locked_keys_matched_tables_and_original_memory(self):
        exam = Exam(dict(self.plan, worlds=3), "cpu")  # 216 rows, two chunks
        net = Recorder()
        core = net.encoder.system.model
        core[0].eval()
        table = torch.zeros(1, requires_grad=True)
        slow = exam.lock(net, table, self.root, 7, "initial", 0)
        self.assertTrue(net.training and core.training)
        self.assertFalse(core[0].training)
        self.assertFalse(slow.requires_grad)
        locked = load_file(self.root/"responses-7-initial-0.safetensors")
        for condition in ("clean","noisy","drift","passive"):
            for n in range(4, 9):
                key = f"{condition}/{n}"
                self.assertEqual(locked[key].shape, (216,128))
                self.assertEqual(locked[key].dtype, torch.int16)
        self.assertNotIn("passive/steps",locked)
        self.assertEqual(locked["clean/steps"][:5].tolist(), [0,1,2,3,4])
        self.assertEqual(locked["clean/choices"][0].tolist(), [19,18,17,16])
        self.assertEqual(locked["clean/steps"].dtype, torch.long)
        self.assertEqual(len([n for n,_,_ in net.calls if not n]), 8)
        self.assertLessEqual(max(len(x) for _,x,_ in net.calls), 144)
        y = exam.cases["clean"][0]
        self.assertTrue(torch.equal(locked["passive/16"], pack(exam.q)^pack(y[:,15:16])))
        self.assertTrue(torch.equal(locked["clean/8"],locked["clean/retained"]))
        support = [0,1,2,3,19,18,17,16]
        nearest = fit("nearest",exam.x[:,support],y[:,support])(exam.q)
        self.assertTrue(torch.equal(locked["clean/nearest"], pack(nearest)))
        self.assertTrue(torch.equal(locked["clean/lookup"],pack(exam.q)))
        self.assertIn("clean/local",locked)
        y[:,16] *= -1
        old = exam.lock(net,table,self.root,7,"loop",1,slow)
        mid = load_file(self.root/"responses-7-loop-1.safetensors")
        self.assertEqual(set(mid), {f"clean/{k}" for k in (4,5,6,7,8,"steps","choices","retained")})
        self.assertTrue(torch.equal(old,slow))
        self.assertTrue(torch.equal(mid["clean/retained"],locked["clean/retained"]))
        self.assertFalse(torch.equal(mid["clean/8"],locked["clean/8"]))
        with self.assertRaises(FileExistsError):
            exam.lock(net,table,self.root,7,"loop",1,slow)
        with self.assertRaises(ValueError):
            exam.lock(net,table,self.root,7,"loop",2)

    @torch.no_grad()
    def test_drift_follows_time_and_unselected_outcomes_do_not_affect_choices(self):
        net = Recorder().eval()
        net.encoder.system.model.eval()
        x = unpack(torch.arange(20)[None].expand(4,-1))
        y = unpack(torch.arange(20,40)[None].expand(4,-1))
        q = unpack(torch.arange(100,106)[None].expand(4,-1))
        old, cut = -y, torch.arange(4,8)[:,None]
        result, memory = _trial(net, None, x, (y,old,cut), q)
        self.assertTrue(torch.equal(net.calls[0][2],pack(old[:,:4])))
        for t in range(4):
            values = torch.where(cut > 4+t, old[:,19-t], y[:,19-t])
            self.assertTrue(torch.equal(net.calls[t+1][2],pack(values)[:,None]))
            self.assertTrue(torch.equal(result[str(5+t)],pack(q)^pack(values)[:,None]))
        y[:,4:16] *= -1
        old[:,4:16] *= -1
        changed, new = _trial(net, None, x, (y,old,cut), -q)
        self.assertTrue(torch.equal(result["choices"],changed["choices"]))
        self.assertTrue(torch.equal(memory,new))

    def test_exception_restores_modes_and_leaves_no_lock(self):
        exam = Exam(self.plan,"cpu")
        net = Recorder()
        net.options = lambda state, candidates, table: (torch.tensor(float("nan")), None)
        with self.assertRaises(FloatingPointError):
            exam.lock(net,torch.zeros(1),self.root,7,"initial",0)
        self.assertTrue(net.training and net.encoder.system.model.training)
        self.assertFalse(list(self.root.iterdir()))

    def test_integrated_ranked_learner_evaluation_leaves_parameters_intact(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(741)
            core = CustomSerena(replace(SerenaConfig.tiny(),width=96)).attach_verifier()
            core.eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(64)
            net.inquiry_value = ReadingValue().eval()
        before = {k:v.clone() for k,v in net.state_dict().items()}
        exam = Exam(self.plan,"cpu")
        slow = exam.lock(net,net.encoder.base.cues,self.root,7,"initial",0)
        self.assertEqual(slow.shape,(72,12,79))
        self.assertTrue(net.training)
        self.assertFalse(core.training or net.inquiry_value.training)
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertTrue(all(torch.equal(before[k],v) for k,v in net.state_dict().items()))
        exam.lock(net,net.encoder.base.cues,self.root,7,"matched",2,slow)
        first,last = [load_file(self.root/f"responses-7-{tag}.safetensors")
                      for tag in ("initial-0","matched-2")]
        self.assertEqual(set(first),set(last))
        self.assertTrue(all(torch.equal(first[k],last[k]) for k in first))
