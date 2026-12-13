import unittest

import torch

from serna.learned_scope import AssociationReader, calibrate_weights, draw, outcome_loss, reverse_valid
from serna.neural_scope import lexical, representation
from serna.scope_experience import practice_panels
from serna.scope_trial import first_is_on


class AssociationReaderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2371)
        self.model = AssociationReader(16,8)
        self.bank = torch.randn(5,7,16)
        self.mask = torch.arange(7) < torch.tensor([2,7,5,3,1])[:,None]
        self.refs = torch.tensor([[0,1,2],[3,1,2],[4,2,1]])

    def test_reverse_prefix_twice(self):
        x = reverse_valid(self.bank,self.mask)
        torch.testing.assert_close(reverse_valid(x,self.mask),self.bank*self.mask[...,None])
        self.assertTrue(torch.equal(x[0,0],self.bank[0,1]))

    def test_padding_and_batch_members_do_not_change_scores(self):
        model, bank = self.model,self.bank
        expected = model.difference(bank,self.mask,self.refs)
        padded = torch.cat((bank,torch.randn(5,4,16)),dim=1)
        extended = torch.nn.functional.pad(self.mask,(0,4))
        padded[~extended] = torch.randn_like(padded[~extended])*5
        actual = model.difference(padded,extended,self.refs)
        torch.testing.assert_close(expected,actual)
        for x,row in zip(expected,self.refs):
            torch.testing.assert_close(x,model.difference(bank,self.mask,row[None])[0])

    def test_physical_swap_and_query_removal(self):
        score = self.model.difference(self.bank,self.mask,self.refs)
        reverse = self.model.difference(self.bank,self.mask,self.refs[:,[0,2,1]])
        torch.testing.assert_close(score,-reverse)
        muted = self.model.difference(self.bank,self.mask,self.refs,muted=True)
        torch.testing.assert_close(muted[0],muted[1])
        self.assertNotEqual(score[0].item(),score[1].item())

    def test_offline_gradients_reach_association_and_value_weights(self):
        score = self.model.difference(self.bank,self.mask,self.refs[:2])
        loss = outcome_loss(score,torch.tensor([1.,-1.]),torch.tensor([0.,1.]))
        loss.backward()
        for p in (self.model.keys.weight,self.model.backward_scan.weight_ih_l0,
                  self.model.forward_scan.weight_ih_l0):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(),0)

    def test_paired_feedback_agrees_only_after_accounting_for_sides(self):
        # Independent IDs for each visible row let the test recover the
        # orientation after random presentation without passing a label.
        refs = torch.arange(12*8*3).view(12,8,3)
        sign = 2*first_is_on().long()-1
        rng = torch.Generator().manual_seed(2815)
        rows,actions,r = draw(refs,sign,rng,batch=1000)
        idx = rows[:,0]//3
        self.assertTrue((idx[::2]//8 != idx[1::2]//8).all())
        order = (rows[:,2]-rows[:,1]).sign()
        reliability = (2*r-1)*actions*order*sign[idx%8]
        torch.testing.assert_close(reliability[::2],reliability[1::2])
        for v in (actions,order,reliability):
            self.assertLess(abs(v.float().mean().item()),.1)

    def test_evaluation_uses_practice_center_only(self):
        train = {"native":self.bank, "mask":self.mask}
        encoded,center = representation(train,"native",7)
        holdout = {"native":self.bank.clone(),"mask":self.mask}
        holdout["native"][1:] *= -4
        changed,_ = representation(holdout,"native",7,center)
        torch.testing.assert_close(encoded[0],changed[0])

    def test_zero_budget_and_opposite_rules(self):
        x = torch.tensor([[[1.],[-1.]],[[1.],[-1.]]])
        v = torch.ones_like(x)
        scores = torch.tensor([[[1.,0.],[0.,1.]],[[0.,1.],[1.,0.]]])
        with torch.inference_mode():
            policy = calibrate_weights(x,v,scores,(0,1,2))
        self.assertFalse(policy[0].any())
        self.assertTrue((policy[1:,0]>0).all() and (policy[1:,1]<0).all())

    def test_lexical_reference_has_no_target_when_words_are_absent(self):
        canonical = practice_panels()["canonical"]
        rows = [("unseen",x,y) for _,x,y in canonical]
        self.assertFalse(lexical(rows,canonical).any())
        self.assertTrue(lexical(canonical,canonical).norm(dim=-1).gt(0).all())
