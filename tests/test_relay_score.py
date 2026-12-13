"""Score changes across lessons separately from changes across adjacent inputs."""
import json
import unittest

import torch

from serna.relay_score import grade, delta


class RelayScoreTests(unittest.TestCase):
    def setUp(self):
        self.active = torch.tensor([11, 3])
        self.truth = -torch.ones(2,2,32,12)
        for i, col in enumerate(self.active):
            self.truth[i,:,::2,col] = 1
            self.truth[i,1,:16,col] *= -1

    def score(self, scores):
        return grade(scores,self.truth,self.active)

    def test_perfect_and_idle(self):
        yes = self.score(self.truth)
        self.assertEqual(yes.pop("per_world"),[1.,1.])
        self.assertEqual(set(yes.values()), {1.})
        idle = self.score(torch.zeros_like(self.truth))
        self.assertEqual(idle, dict(primary=.5, per_world=[.5,.5], control=.5, exact=.5,
                                    both=0., changed=0., adjacent=0.))
        json.dumps(idle,allow_nan=False)

    def test_per_world_and_two_pair_types(self):
        scores = self.truth.clone()
        scores[1,1,:16] = scores[1,0,:16]
        scores[...,0] *= -1   # an irrelevant output still counts in exact rows
        r = self.score(scores)
        self.assertEqual(r, dict(primary=.75,per_world=[1.,.5],control=1.,exact=0.,
                                 both=.5,changed=.5,adjacent=.75))
        wrong = self.score(-self.truth)
        self.assertEqual((wrong["changed"],wrong["both"]),(1.,0.))
        self.assertEqual(delta(r,wrong),dict(mean=.75,low=.5,high=1.))
        self.assertEqual(delta(wrong,r),dict(mean=-.75,low=-1.,high=-.5))
        self.assertEqual(delta(r,r),dict(mean=0.,low=0.,high=0.))

    def test_single_world_and_invalid_keys(self):
        r = grade(self.truth[:1],self.truth[:1],self.active[:1])
        self.assertEqual(delta(r,r),dict(mean=0.,low=0.,high=0.))
        with self.assertRaises(ValueError):
            delta(r,self.score(self.truth))
        with self.assertRaises(ValueError):
            self.score(self.truth*float("nan"))
        self.truth[1,0,0,3] *= -1
        with self.assertRaises(ValueError):
            self.score(self.truth)
