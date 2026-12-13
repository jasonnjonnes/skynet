"""The paired exam runs against an integrated miniature CPU generation."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from serna.transfer_exam import BUDGETS, MAX_BATCH, _lookup, _paired, examine
from serna.transfer_panels import CONDITIONS, panel
from tests.test_base import tiny_base


class TransferExamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1101)
            cls.base = tiny_base(Path("."))
            cls.base.upgrade_writer()
            cls.base.upgrade_plasticity()
            cls.base.enable_transfer()

    def test_equal_early_counts_tie_across_budgets(self):
        arms = {"a":{"world_exact":[[0.,1/24,2/24,6/24,0.]]},
                "b":{"world_exact":[[0.,0.,0.,9/24,1.]]}}
        pair = _paired(arms,"a","b")
        self.assertEqual((pair["wins"],pair["losses"],pair["early"]),(0,0,0.))

    def test_all_controls_and_original_state_preserved(self):
        base = self.base
        net = base.net
        bank = net.skills
        before = deepcopy((base.core.state_dict(),net.state_dict()))
        original = net.observe
        sizes = []
        def observe(state,x,y,table):
            sizes.append(len(x))
            return original(state,x,y,table)
        with patch.object(net,"observe",side_effect=observe), \
             patch.object(net.transfer,"remember",side_effect=AssertionError("published exam")), \
             patch.object(net.writer,"remember",side_effect=AssertionError("published profile")):
            report = examine(base,13571,5)
        json.dumps(report,allow_nan=False)
        self.assertEqual(report["budgets"],BUDGETS)
        self.assertEqual(report["arms"]["lookup"]["hits"],0)
        self.assertLessEqual(max(sizes), MAX_BATCH)
        self.assertEqual(set(report["arms"]),set(CONDITIONS) | {"shuffled","parent","no_binding",
            "fixed_binding","no_paths","no_bank","no_bank_no_binding","lookup"})
        for name,arm in report["arms"].items():
            self.assertEqual(len(arm["world_exact"]),5)
            self.assertEqual(len(arm["active"]),5)
            self.assertAlmostEqual(sum(arm["exact"][:4])/4,arm["early"])
            self.assertAlmostEqual(sum(arm["per_world"])/5,arm["early"])
            if name in CONDITIONS:
                self.assertEqual(arm["source_before"],arm["source_after"])
        for name,pair in report["paired"].items():
            a,b = name.split("_minus_")
            self.assertAlmostEqual(pair["early"],report["arms"][a]["early"]-report["arms"][b]["early"])
        self.assertIs(net.skills,bank)
        self.assertEqual(bank.index.cache,{})
        self.assertTrue(net.transfer.enabled)
        self.assertTrue(base.core.group_paths)
        torch.testing.assert_close((base.core.state_dict(),net.state_dict()),before,rtol=0,atol=0)

    def test_exam_keys_cannot_change_predictions(self):
        base = self.base
        data = panel(312,1,exam=True,bits=base.net.bits)
        changed = replace(data,truth=-data.truth,original_truth=-data.original_truth,
                          active=data.active.roll(1,1))
        predict = base.net.predict
        def replay(keys):
            seen = []
            def probe(*args,**kwargs):
                y = predict(*args,**kwargs)
                seen.append(y.clone())
                return y
            with patch("serna.transfer_exam.panel",return_value=keys), \
                 patch.object(base.net,"predict",side_effect=probe):
                value = examine(base,312,1)
            return seen,value
        before,first = replay(data)
        after,second = replay(changed)
        self.assertTrue(before)
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        self.assertNotEqual(first["arms"]["remapped"]["active"],second["arms"]["remapped"]["active"])

    def test_failed_ablations_restore_switches_and_library(self):
        base, net = self.base,self.base.net
        bank = net.skills
        empty = net.empty
        def fail(batch):
            if not base.core.group_paths and not net.transfer.enabled:
                raise RuntimeError("interrupted parent control")
            return empty(batch)
        with patch.object(net,"empty",side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,"interrupted parent"):
                examine(base,12,1)
        self.assertIs(net.skills,bank)
        self.assertTrue(net.transfer.enabled)
        self.assertTrue(base.core.group_paths)

    def test_lookup_reads_both_sources_and_no_future_target(self):
        data = panel(302,1,exam=True,bits=7)
        sx = data.source_x[:1]
        tx = data.target_x[:1]
        q = torch.cat((sx[:,:1],tx[:,7:8],data.queries[:1,:1]),1)
        score,hits = _lookup(sx,-sx,tx,-tx,q)
        self.assertEqual(hits,7)
        self.assertTrue((score[:,:,0]==1).all())
        self.assertTrue((score[:,:3,1]==-1).all())
        self.assertTrue((score[:,3:,1]==1).all())
        self.assertTrue((score[:,:,2]==-1).all())
