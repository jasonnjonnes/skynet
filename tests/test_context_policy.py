import unittest

import torch

from serna.context_policy import lexical, select
from serna.context_trial import situation
from serna.context_phrases import PHRASES
from serna.context_wording import decisions, rewrite


class PolicyTests(unittest.TestCase):
    def test_local_matching_shortcuts(self):
        a, b = (situation(x,True,"same") for x in (False,True))
        for kind in ("bag", "adjacent"):
            self.assertEqual(lexical(a,kind),lexical(b,kind))
        self.assertNotEqual(lexical(a,"pair"),lexical(b,"pair"))

    def test_context_activity_interaction(self):
        # Which situation wins switches with the activity.
        x = torch.tensor([[[1.],[1.],[-1.],[-1.]]])
        v = torch.eye(2).repeat(2,1).unsqueeze(0)
        target = torch.tensor([[0,1,1,0]])
        selected=[]
        def reward(t,choice):
            selected.append(int(choice.item()))
            return choice.eq(target[:,t]).float()
        _, matrix = select(x,v,reward=reward)
        old = matrix.clone()
        choices, _ = select(x,v,weights=matrix)
        swapped, _ = select(-x,v,weights=matrix)
        self.assertEqual(len(selected),4)
        self.assertTrue(torch.equal(choices,target))
        self.assertTrue(torch.equal(swapped,1-target))
        self.assertTrue(torch.equal(old,matrix))
        with self.assertRaises(ValueError):
            select(x,v,reward=reward,weights=matrix)
        with self.assertRaises(ValueError):
            select(x,v,reward=lambda t,a: torch.ones(1,2))

    def test_no_lookahead(self):
        g = torch.Generator().manual_seed(91)
        x = torch.randn(2,7,9,generator=g)
        v = torch.randn(2,7,4,generator=g)
        small,_ = select(x[:,:4],v[:,:4],reward=lambda t,a:a.float())
        full,_ = select(x,v,reward=lambda t,a:a.float())
        self.assertTrue(torch.equal(small,full[:,:4]))


    def test_heldout_phrases_preserve_the_bag(self):
        self.assertEqual(len({r[0] for r in PHRASES}),20)
        for _, group, on, off in PHRASES:
            a,b = (rewrite(situation(x, True, "same"),on,off) for x in (True,False))
            self.assertNotEqual(a,b)
            self.assertEqual(lexical(a,"bag"),lexical(b,"bag"))
            if group=="new":
                self.assertNotRegex(a.lower(),r"\b(on|off|lit|dark)\b")

    def test_batched_probe_is_the_frozen_critic(self):
        gen=torch.Generator().manual_seed(81)
        weights=torch.randn(4,8,11,generator=gen)
        inputs=torch.randn(4,32,8,generator=gen)
        cue=torch.randn(4,32,11,generator=gen)
        chosen,_=select(cue,inputs,weights=weights)
        self.assertTrue(torch.equal(chosen,decisions(weights,inputs,cue)))
