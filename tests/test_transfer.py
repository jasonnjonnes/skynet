"""Checks for role alignment, causal feedback, and joint sleep credit."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

import torch

from serna.transfer import RelationalTransfer
from serna.transfer_build import fit
from serna.transfer_panels import panel
from serna.transfer_sleep import review
from serna.world_value import fork
from tests.test_base import tiny_base


class TransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def model(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(21593)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            base.enable_transfer()
            return base

    def test_encoding_equivariant_to_relabelling_and_stream_order(self):
        ext = RelationalTransfer(12,8)
        data = panel(901,5,exam=False)
        x,y = data.source_x,data.source_y
        order = torch.arange(12).roll(3)
        r = ext.encode(x,y)
        r2 = ext.encode(x.flip(1)[:,:,order],y.flip(1)[:,:,order])
        torch.testing.assert_close(r[:,order],r2,atol=1.e-5,rtol=1.e-5)
        self.assertFalse(ext.encode(x,x)[...,4].any())
        with self.assertRaises(ValueError):
            ext.encode(x[:,:0],y[:,:0])

    @torch.no_grad()
    def test_output_evidence_can_reward_or_weaken_a_mapping(self):
        ext = RelationalTransfer(7,3)
        binding = ext.start(torch.ones(2,7,5))
        w = torch.zeros(2,7,29)
        w[...,0] = 1.
        binding = replace(binding,gain=torch.ones(2,7),weights=w)
        x = torch.ones(2,1,7)
        y = x.clone()
        y[0] *= -1
        obs = ext.feedback(binding,torch.zeros_like(x),x,y)
        self.assertTrue((obs.credit[0]>0).all())
        self.assertTrue((obs.credit[1]<0).all())
        self.assertFalse(binding.credit.any())

    def test_live_lesson_excludes_prior_states_before_drawing_roles(self):
        p = panel(103,4,exam=False)
        prior = p.source_x[:4].flatten(0,1)
        revised = panel(103,4,exam=False,exclude=prior)
        used = torch.cat((revised.source_x,revised.target_x,revised.queries),1)
        self.assertFalse((used[:,:,None]==prior).all(-1).any())
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            panel(70,1,exam=False,bits=7,exclude=panel(70,1,exam=False,bits=7).source_x[0])

    @torch.no_grad()
    def test_temporary_paths_and_curiosity_are_private_to_a_branch(self):
        base = self.model()
        net = base.net
        data = panel(201,5,exam=False,bits=7)
        s,_ = net.observe(net.empty(5),data.source_x[:5],data.source_y[:5],base.table)
        first = net.transfer_from(s)
        self.assertFalse(first.memory.fast.any())
        self.assertFalse(first.memory.slow.any())
        self.assertFalse(first.native.pathways.any())
        self.assertFalse(first.experience.x.numel())
        next_state,_ = net.observe(first,data.target_x[:5,:4],data.target_y[:5,:4],base.table)
        x = data.target_x[:5,4:]
        score = net.transfer.disagreement(next_state.binding,x)
        self.assertGreater(float(score.max()),0.)
        self.assertGreater(float(score.std(dim=1).max()),0.)
        with_bonus = net.options(next_state,x,base.table)[1]
        net.transfer.curiosity = False
        self.assertFalse(torch.equal(with_bonus,net.options(next_state,x,base.table)[1]))
        alt = fork(next_state,torch.tensor([1,1]))
        alt.binding.roles.zero_()
        self.assertTrue(next_state.binding.roles.any())
        self.assertFalse(net.transfer.count)
        self.assertIsNone(net.empty(1).binding)

    def test_practice_and_joint_sleep_have_distinct_ownership(self):
        base = self.model()
        net = base.net
        writer = {k:v.clone() for k,v in net.writer.state_dict().items()}
        self.assertGreater(fit(base,steps=2,n=2),0)
        torch.testing.assert_close(writer,net.writer.state_dict(),rtol=0,atol=0)
        self.assertEqual(net.transfer.count.item(),0)
        d = panel(992,1,exam=False,bits=7)
        for a,b in ((d.source_x[0:1],d.source_y[0:1]),(d.target_x[0:1],d.target_y[0:1])):
            base.learn(a[:,:8],b[:,:8],a[:,8:16],b[:,8:16])
        before = {k:v.clone() for k,v in net.transfer.named_buffers()}
        for group in base.opt.param_groups:
            for p in group["params"]:
                p.requires_grad_(True)
        result = review(net,base.table,base.opt,4567)
        self.assertTrue(result["replayed_pair"])
        self.assertGreater(result["grad_norm"],0)
        for mod in (net.writer,net.transfer):
            self.assertTrue(any(p.grad is not None and p.grad.any() for p in mod.parameters()))
        for k,t in net.transfer.named_buffers():
            if k!="reviews":
                self.assertTrue(torch.equal(t,before[k]))
        self.assertEqual(int(net.transfer.reviews),1)
