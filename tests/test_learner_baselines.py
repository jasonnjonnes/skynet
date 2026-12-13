"""The non-neural reference learners have no access to exam answers."""
import unittest

import torch

from serna.hybrid_comparison import _sgd
from serna.learner_baselines import predict, SGD_RATE
from serna.subconscious import effect, features, forecast


class LearnerBaselineTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(4713)
        self.x,self.y,self.q = (torch.randint(2,(3,n,12),generator=rng).float()*2-1
                               for n in (16,16,32))

    def test_curve_matches_direct_online_gradient(self):
        x,y,q = self.x,self.y,self.q
        with torch.inference_mode():
            outputs = predict(x,y,q)
        self.assertEqual(set(outputs),{"sgd","lookup","nearest","majority","local","triple","ridge"})
        for scores in outputs.values():
            self.assertEqual(scores.shape,(3,5,32,12))
            self.assertTrue(scores.isfinite().all())
            self.assertFalse(scores.requires_grad)
        matrix = torch.zeros(3,12,79)
        snapshots = []
        for i in range(16):
            matrix = _sgd(matrix,features(x[:,i]),effect(x[:,i],y[:,i]),SGD_RATE)
            if i+1 in (1,2,4,8,16):
                snapshots.append(forecast(matrix,features(q)))
        torch.testing.assert_close(outputs["sgd"],torch.stack(snapshots,1))

    def test_no_future_evidence_or_shared_memory(self):
        x,y,q = self.x,self.y,self.q
        original = predict(x,y,q,(0,4,16))
        other = y.clone()
        other[0,4:] *= -1
        changed = predict(x,other,q,(0,4,16))
        truncated = predict(x[:,:4],y[:,:4],q,(4,))
        for k,scores in original.items():
            self.assertFalse((scores[:,0]>0).any())
            torch.testing.assert_close(scores[:,:2],changed[k][:,:2])
            torch.testing.assert_close(scores[1:],changed[k][1:])
            torch.testing.assert_close(scores[:,1],truncated[k][:,0])
        self.assertFalse(torch.equal(original["sgd"][0,-1],changed["sgd"][0,-1]))

    def test_bad_budget(self):
        for budgets in ((),(2,1),(1,1),(-1,),(17,)):
            with self.assertRaises(ValueError):
                predict(self.x,self.y,self.q,budgets)
