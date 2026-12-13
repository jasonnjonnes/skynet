"""Reference controls see observed state transitions, never the simulator."""
import unittest

import torch

from serna.relay_tables import predictions


class RelayTableTests(unittest.TestCase):
    def test_empty_and_bad_sensor_rows(self):
        q = torch.ones(2,3,12)
        result = predictions(q[:,:0],q[:,:0],q)
        self.assertEqual(set(result), {"lookup","majority","nearest","local","triple"})
        for scores in result.values():
            torch.testing.assert_close(scores,-q)
        for invalid in ((q,q[:1],q),(q,q,q[:1]),(q,q,0*q),(q,q,q[:,:,:11])):
            with self.assertRaises(ValueError):
                predictions(*invalid)

    def test_lookup_uses_last_record_and_nearest_transfers_changes(self):
        x = torch.ones(1,3,12)
        x[:,2,:3] = -1
        y = x.clone()
        y[:,1,0] *= -1
        y[:,2,1] *= -1
        q = x.clone()
        q[:,1,3] = -1  # nearest to the conflicting duplicates
        q[:,2,1] *= -1  # nearest to the final observation
        result = predictions(x,y,q)
        self.assertEqual((result["lookup"] > 0).nonzero().tolist(), [[0,0,0]])
        self.assertEqual((result["nearest"] > 0).nonzero().tolist(), [[0,2,1]])
        self.assertFalse((result["majority"] > 0).any())

    def test_fresh_rows_and_isolated_opposite_worlds(self):
        x = torch.ones(2,4,12,dtype=torch.int8)
        x[:,:,6] = torch.tensor([-1,-1,1,1])
        x[:,:,9] = torch.tensor([-1,1,-1,1])
        q = x.flip(1)
        q[:,:,0] *= -1

        def change(a):
            result = -torch.ones_like(a)
            result[:,:,1] = a[:,:,6]
            result[:,:,4] = a[:,:,6]*a[:,:,9]
            result[:,:,8] = torch.maximum(a[:,:,6],a[:,:,9])
            result[:,:,11] = 1
            result[1] *= -1
            return result

        y = -x*change(x)
        before = x.clone(),y.clone(),q.clone()
        result = predictions(x,y,q)
        torch.testing.assert_close((x,y,q),before)
        for scores in result.values():
            self.assertEqual(scores.shape,q.shape)
            self.assertEqual(scores.dtype,torch.float32)
            self.assertEqual(scores.device.type,"cpu")
        torch.testing.assert_close(result["local"],change(q).float())
        torch.testing.assert_close(result["triple"],change(q).float())
        torch.testing.assert_close(result["nearest"],change(q).float())
        self.assertTrue((result["lookup"] == -1).all())
        torch.testing.assert_close(result["majority"][:,:,8],change(q)[:,:,11].float())
        # Degree-one and parity marginals tie. Match the hold-on-ties convention.
        self.assertTrue((result["majority"][:,:,[1,4]] == -1).all())

    def test_triple_learns_parity_beyond_pairwise_tables(self):
        x = torch.ones(1,8,12)
        x[0,:,[2,5,10]] = torch.cartesian_prod(*[torch.tensor([-1.,1.])]*3)
        q = x.roll(3,1)
        q[:,:,7] = -1

        def parity(rows):
            changes = -torch.ones_like(rows)
            changes[:,:,4] = rows[:,:,[2,5,10]].prod(-1)
            changes[:,:,11] = rows[:,:,2]*rows[:,:,10]
            return changes

        scores = predictions(x,-x*parity(x),q)
        self.assertTrue((scores["local"][:,:,4] == -1).all())
        torch.testing.assert_close(scores["triple"],parity(q))
