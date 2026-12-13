from types import SimpleNamespace
import unittest

import torch

from serna.continual_sleep import generation, prepare
from serna.custom import CustomSerena, SerenaConfig
from serna.world_development import examples
from serna.world_value import ReadingValue


class ContinualSleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @staticmethod
    def start(deploy):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(915)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(64, bits=7)
            inquiry, opt = prepare(net, ReadingValue(), deploy=deploy)
        return net, inquiry, opt

    def test_only_deployed_policy_changes_after_first_sleep(self):
        snapshots = []
        for deploy in (True, False):
            net, inquiry, opt = self.start(deploy)
            core = net.encoder.system.model
            initial = {k:v.clone() for k,v in inquiry.active.state_dict().items()}
            patch, records, choices, stats = generation(
                net, opt, inquiry, SimpleNamespace(pending=None), net.encoder.base,
                seed=7, cycle=1, updates=2, batch=4)
            self.assertTrue(patch.size)
            self.assertEqual(len(records), 8)
            self.assertTrue(all(len(set(row)) == 4 for row in choices.tolist()))
            self.assertEqual(stats["policy"]["decisions"], 32)
            self.assertEqual(stats["library"]["episodes"],8)
            self.assertEqual(stats["library"]["slots"],len(net.skills.library))
            self.assertGreater(stats["policy"]["rms_prediction_change"], 0)
            self.assertEqual(len(inquiry.history), 1)
            self.assertFalse(inquiry.pending)
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in core.parameters()))
            self.assertTrue(all(p.grad is None for p in inquiry.active.parameters()))
            for module in (net.communication, net.concepts, net.writer, inquiry.shadow):
                self.assertTrue(any(p.grad is not None and p.grad.count_nonzero()
                                    for p in module.parameters()))
            for k,v in inquiry.active.state_dict().items():
                expected = inquiry.shadow.state_dict()[k] if deploy else initial[k]
                self.assertTrue(torch.equal(v, expected))
            snapshots.append((choices, net.writer.state_dict(), inquiry.shadow.state_dict()))
        for left,right in zip(*snapshots, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_practice_labels_only_affect_fork_scores(self):
        net, inquiry, _ = self.start(True)
        table = net.encoder.base.cues
        x,y,q,t,_ = examples(321, 4, 7, table.device, "mixed")
        state, _ = net.observe(net.empty(4), x[:,:4], y[:,:4], table)
        before = state.native.snapshot()
        _, gains = net.options(state, x[:,4:20], table)
        taken = torch.zeros_like(gains, dtype=torch.bool)
        taken[:,0] = True
        def select(outcomes, targets):
            return inquiry(net, state, table, x[:,4:20], outcomes, q, targets, gains,
                           taken, torch.Generator().manual_seed(88))
        chosen = select(y[:,4:20], t)
        repeated = select(-y[:,4:20], -t)
        self.assertTrue(torch.equal(chosen, repeated))
        self.assertFalse((chosen == 0).any())
        self.assertTrue(torch.equal(inquiry.pending[0][0], inquiry.pending[1][0]))
        self.assertEqual(state.native.snapshot(), before)
        self.assertFalse(any(v.requires_grad for pair in inquiry.pending for v in pair))
