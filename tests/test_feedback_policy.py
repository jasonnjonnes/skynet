import unittest
import torch

from serna.feedback_policy import Critic
from serna.feedback_trial import play


class ControllerTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(947)
        self.h = torch.randn(5,16,2,12, generator=rng)
        x = torch.randn(5,16,2,4, generator=rng)
        self.x = torch.nn.functional.normalize(x, dim=-1)

    def test_delayed_scalar_only_and_prefix(self):
        events = []
        def success(t, actions):
            self.assertEqual(t,len(events))
            events.append(actions.clone())
            return torch.ones(5)
        actions, _ = play("joint",self.h,self.x,feedback=success)
        self.assertTrue(torch.equal(actions,torch.stack(events,1)))
        cut, _ = play("joint",self.h[:,:7],self.x[:,:7],feedback=lambda t,a: torch.ones(5))
        self.assertTrue(torch.equal(actions[:,:7],cut))
        head = Critic(5,12,4)
        with self.assertRaises(ValueError):
            head.update(self.h[:,0],self.x[:,0],actions[:,0],torch.ones(5,2))

    def test_freeze_and_restore(self):
        actions, weights = play("frozen",self.h,self.x,feedback=lambda t,a: torch.ones(5))
        final, restored = play("joint",self.h[:,12:],self.x[:,12:],snapshot=weights)
        self.assertTrue(torch.equal(final,actions[:,12:]))
        for k,v in weights.items():
            self.assertTrue(torch.equal(v,restored[k]))

    def test_channels_independent(self):
        def reward(t, actions):
            return (1-actions).float()
        for kind, h, x in (("native",self.h,-self.x),("activity",-self.h,self.x)):
            a,s = play(kind,self.h,self.x,feedback=reward)
            b,t = play(kind,h,x,feedback=reward)
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(torch.equal(s["weight"],t["weight"]))
