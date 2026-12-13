from types import SimpleNamespace
import unittest

import torch

from serna.circuit_panels import pack, unpack
from serna.world_inquiry import inquire


class MockStream:
    def __init__(self):
        self.seen = []
        self.pools = []

    def empty(self, batch):
        return SimpleNamespace(monitor={"n": 0}, last=None)

    def observe(self, state, x, y, table):
        assert not torch.is_grad_enabled()
        self.seen.append((state.monitor["n"], pack(x).clone()))
        state.monitor["n"] += x.size(1)
        state.last = y[:, -1]
        return state, None

    def predict(self, state, x, table):
        # Magnitude determines uncertainty. The predicted change records
        # exactly the last observed value so post-stop effects are visible.
        return state.last[:, None] * (pack(x)+1)[..., None]

    def options(self, state, candidates, table):
        self.pools.append(pack(candidates).clone())
        t = state.monitor["n"] - 4
        # Alternate first and last. Each of rows 0..3 requests a stop only
        # at its own step, testing that later decisions cannot undo it.
        priority = pack(candidates).float() * (-1 if t % 2 else 1)
        stop = torch.arange(len(candidates)) == t
        gains = priority + torch.where(stop[:, None], -25., 25.)
        return torch.nn.functional.pad(gains, (0, 1)), gains


class InquiryTests(unittest.TestCase):
    def setUp(self):
        self.x = unpack(torch.arange(20).expand(5, -1))
        self.y = unpack(torch.arange(200, 220).expand(5, -1))
        self.q = unpack(torch.arange(100, 106).expand(5, -1))

    def test_sequential_choices_isolated_monitors_and_elective_stop(self):
        net = MockStream()
        result = inquire(net, None, self.x, self.y, self.q)
        self.assertEqual([n for n, _ in net.seen], [0] + [4, 5, 6, 7]*3)
        self.assertEqual([pool.size(1) for pool in net.pools], [16, 15, 14, 13])
        self.assertEqual(result["learned_choices"][0].tolist(), [19, 4, 18, 5])
        self.assertEqual(result["uncertainty_choices"][0].tolist(), [4, 5, 6, 7])
        self.assertEqual(result["steps"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(result["gains"].shape, (5, 4))
        self.assertTrue(all(v.device.type == "cpu" for v in result.values()))
        for i, name in enumerate(("learned", "random", "uncertainty")):
            choices = result[name+"_choices"]
            self.assertTrue(((choices >= 4) & (choices < 20)).all())
            self.assertTrue((choices.sort().values.diff() > 0).all())
            actual = torch.cat([x for _, x in net.seen[1+i*4:5+i*4]], 1)
            self.assertTrue(torch.equal(choices, actual))
            self.assertEqual(result[name].dtype, torch.int16)
            expected = pack(self.q) ^ (choices[:, -1:] + 200)
            self.assertTrue(torch.equal(result[name], expected))
        for policy, elective in (("learned", "elective"), ("random", "matched")):
            self.assertTrue(torch.equal(result[elective][0], result["initial"][0]))
            for i in range(1, 5):
                idx = result[policy+"_choices"][i, i-1]
                self.assertTrue(torch.equal(result[elective][i], pack(self.q[i]) ^ (idx+200)))

    def test_selection_does_not_expose_future_results_or_query_inputs(self):
        a = inquire(MockStream(), None, self.x, self.y, self.q, seed=17)
        b = inquire(MockStream(), None, self.x, self.y, -self.q, seed=17)
        for name in ("learned", "random", "uncertainty"):
            idx = a[name+"_choices"]
            self.assertTrue(torch.equal(idx, b[name+"_choices"]))
            altered = self.y.clone()
            altered[:, 4:] *= -1
            rows = torch.arange(5)[:, None]
            altered[rows, idx] = self.y[rows, idx]
            c = inquire(MockStream(), None, self.x, altered, self.q, seed=17)
            self.assertTrue(torch.equal(a[name], c[name]))
        other = inquire(MockStream(), None, self.x, self.y, self.q, seed=18)
        self.assertFalse(torch.equal(a["random_choices"], other["random_choices"]))

    def test_incomplete_history_rejected(self):
        with self.assertRaises(ValueError):
            inquire(MockStream(), None, self.x[:, :-1], self.y[:, :-1], self.q)


if __name__ == "__main__":
    unittest.main()
