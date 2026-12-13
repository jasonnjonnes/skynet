import unittest

import torch

from serna.verifier_targets import targets


def signed(codes, width=4):
    bits = (torch.tensor(codes)[:, None] >> torch.arange(width)) & 1
    return (2*bits.float()-1)[None]


class VerifierTargetTests(unittest.TestCase):
    def setUp(self):
        self.x = signed([0, 15])
        self.history = signed([1, 14])
        self.q = signed([2, 4, 7, 13])
        self.truth = signed([10, 4, 3, 8])

    def forecasts(self, *wrong):
        scores = self.truth.clone()
        # A single incorrect device invalidates a whole answer.
        scores[0, list(wrong), 0] *= -1
        return scores.requires_grad_()

    def test_local_opportunity_and_net_gain_are_distinct(self):
        inputs = (self.forecasts(0,2,3), self.forecasts(1,3),
                  self.forecasts(2,3), self.forecasts(0,3))
        pre, post = targets(*inputs, self.truth, self.x, self.history, self.q)
        # Each current input has two equally near probes. A lost correct
        # answer can coexist with both a local gain and a net improvement.
        torch.testing.assert_close(pre, torch.tensor([[[.75,.5,.5], [.75,1.,.5]]]))
        torch.testing.assert_close(post, torch.tensor([[1.,.5,0.]]))
        self.assertFalse(pre.requires_grad or post.requires_grad)
        order = torch.tensor([3,1,2,0])
        reordered = targets(*(t[:, order] for t in inputs), self.truth[:, order],
                            self.x, self.history, self.q[:, order])
        torch.testing.assert_close(reordered, (pre, post))

    def test_empty_history_and_tied_fourth_neighbor_on_32_probes(self):
        # Hamming shells of 3, 5 and 24 probes. The fourth closest probe
        # belongs to shell two, so the whole neighborhood contains eight.
        codes = []
        for distance, limit in ((1,3), (2,5), (3,24)):
            codes.extend([i for i in range(128) if i.bit_count() == distance][:limit])
        q, x = signed(codes, 7), signed([0], 7)
        truth = -torch.ones_like(q)
        after = torch.zeros_like(q)  # A zero logit preserves the original bit.
        before = after.clone()
        before[:, :4] = 1
        after[:, 3] = 1
        pre, post = targets(before, after, -truth, truth, truth, x, x[:, :0], q)
        torch.testing.assert_close(pre, torch.tensor([[[0., .5, .375]]]))
        torch.testing.assert_close(post, torch.tensor([[1., 0., 1.]]))

    def test_batch_isolation_and_no_reward_for_confident_wrong_answers(self):
        x = self.x.expand(2,-1,-1)
        history = torch.cat((self.x, self.history))
        truth = torch.cat((self.truth, -self.truth))
        before = self.truth.expand_as(truth)
        pre, post = targets(before, 100*before, before, -before,
                            truth, x, history, self.q.expand_as(truth))
        torch.testing.assert_close(pre[0], torch.tensor([[1.,0.,0.], [1.,0.,0.]]))
        torch.testing.assert_close(pre[1], torch.tensor([[.75,1.,0.], [.75,1.,0.]]))
        torch.testing.assert_close(post, torch.tensor([[0.,1.,0.], [0.,0.,1.]]))

    def test_bad_measurements_rejected(self):
        a = self.forecasts()
        with self.assertRaises(ValueError):
            targets(a, a, a, a, self.truth, self.x, self.history, self.q[:, :-1])
        with self.assertRaises(ValueError):
            targets(a, a, a, a, self.truth*0, self.x, self.history, self.q)
        with self.assertRaises(FloatingPointError):
            targets(a, a*torch.nan, a, a, self.truth, self.x, self.history, self.q)


if __name__ == "__main__":
    unittest.main()
