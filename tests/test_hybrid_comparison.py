"""Tests for the CPU writer comparison. No archived model or CUDA required."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

from serna.base import _digest, _identity
from serna.archived_writer import ArchivedWriter
from serna.circuit_panels import pack
from serna.hybrid_comparison import (
    _reopen, _starts, compare, grade, load_writer, panel, predict,
)
from serna.hybrid_writer import HybridWriter
from serna.subconscious import Subconscious


class HybridComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_disjoint_private_inputs_and_exactly_one_rule_changes(self):
        def inputs(data):
            return pack(torch.cat([data.cues, data.replacement, data.queries], 1)[:, :, 1:13])
        train, _ = panel(42, 2, exam=False)
        test, labels = panel(43, 2, exam=True)
        self.assertFalse(set(inputs(train).flatten().tolist()) & set(inputs(test).flatten().tolist()))
        self.assertEqual(len(train.cues), 6)
        self.assertEqual(len(test.cues), 8)
        for row in inputs(test):
            self.assertEqual(len(row.unique()), 56)
        self.assertTrue(((labels.first != labels.second).sum(-1) == 1).all())
        self.assertTrue(torch.equal((labels.first != labels.second).long().argmax(-1),
                                    labels.active[:, :1].expand(-1, 32)))

    def test_writes_unchanged_by_exam_queries_or_future_feedback(self):
        lesson, answers = panel(912, 1, exam=True)
        writer = HybridWriter()
        calls = []
        def capture(module, inputs, result):
            self.assertFalse(torch.is_grad_enabled())
            calls.append(result[0].fast.clone())
        visit = writer.register_forward_hook(capture)
        try:
            pred = predict(lesson, writer=writer)
            reference = tuple(calls)
            calls.clear()
            shuffled = replace(lesson, queries=lesson.queries.flip(1))
            permuted = predict(shuffled, writer=writer)
            self.assertEqual(len(calls), 32)
            for a,b in zip(reference, calls, strict=True):
                self.assertTrue(torch.equal(a, b))
            for x,y in zip(pred, permuted, strict=True):
                torch.testing.assert_close(x.flip(-2), y)
            altered = predict(replace(lesson, corrections=-lesson.corrections), writer=writer)
            for i in (0, 1):
                self.assertTrue(torch.equal(pred[i], altered[i]))
            self.assertEqual(grade(pred, answers)["mean_exact"].shape, (4,))
        finally:
            visit.remove()

    def test_observation_order_and_batch_isolation(self):
        lesson, _ = panel(56, 1, exam=True)
        one = replace(lesson, **{k:v[:1] for k,v in vars(lesson).items()})
        fixed = HybridWriter()
        fixed.mode = "fixed"
        for writer in (HybridWriter(), fixed, Subconscious(), ArchivedWriter(), None):
            params = {"rate":.01} if writer is None else {"writer":writer}
            for batched,single in zip(predict(lesson, **params), predict(one, **params), strict=True):
                torch.testing.assert_close(batched[:1], single, atol=1.e-5, rtol=1.e-5)

    def test_no_inherited_parameters_in_fresh_arms(self):
        parent = Subconscious()
        altered = Subconscious()
        with torch.no_grad():
            for p in altered.parameters():
                p.zero_()
        first = _starts(parent, 731)
        second = _starts(altered, 731)
        self.assertNotIsInstance(first["hybrid"], Subconscious)
        self.assertIs(type(first["original"]), Subconscious)
        self.assertIs(type(first["archived"]), ArchivedWriter)
        for mode in ("hybrid", "original"):
            torch.testing.assert_close(first[mode].state_dict(), second[mode].state_dict(), atol=0, rtol=0)
        for mode in ("pretrained", "archived"):
            for k,v in parent.state_dict().items():
                self.assertTrue(torch.equal(first[mode].state_dict()[k], v))
                self.assertFalse(second[mode].state_dict()[k].count_nonzero())

    def test_fixed_ablation_is_independent_of_learned_weights(self):
        lesson, _ = panel(13, 1, exam=True)
        writer = HybridWriter()
        writer.mode = "fixed"
        first = predict(lesson, writer=writer)
        with torch.no_grad():
            for p in writer.parameters():
                p.zero_()
        for a,b in zip(first, predict(lesson, writer=writer), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_transplant_and_source_integrity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = Subconscious().state_dict()
            shard = root/"model-001.safetensors"
            state = {"native_writer."+k:v for k,v in original.items()}
            save_file(state, shard)
            index = root/"model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map":dict.fromkeys(state,shard.name)}))
            files = {p.name:_digest(p) for p in (index,shard)}
            space = _identity(files,{})
            identity = _identity({},space)
            (root/"base.json").write_text(json.dumps(dict(
                files=files, space=space, config={}, state={}, identity=identity)))
            report = compare(root, root/"run", steps=1, batch=1, seeds=1, n=1, controller_seed=731)
            self.assertEqual(identity, report["plan"]["parent"])
            self.assertEqual(len(report["arms"]), 10)
            self.assertEqual(report["plan"]["primary"], ["original", "hybrid"])
            self.assertEqual(report["plan"]["writer_architecture"], "serena-hybrid-2")
            self.assertEqual(report["plan"]["controller_seed"], 731)
            self.assertEqual(report["plan"]["worlds_per_step"], 3)
            self.assertEqual(report["plan"]["total_exam_worlds"], 4)
            for name in ("hybrid", "original", "pretrained", "archived"):
                before = "initial" if name == "hybrid" else name+"_initial"
                for stem in (before, name):
                    path = root/"run"/(stem+".safetensors")
                    self.assertEqual(report["plan"]["sha256"][stem], _digest(path))
                self.assertIn(name, report["transplantation"])
                self.assertEqual(len(report["training"][name]["steps"]), 1)
            early = _reopen(root/"run/initial.safetensors", "hybrid")
            late = _reopen(root/"run/hybrid.safetensors", "hybrid")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(731)
                wanted = HybridWriter()
            torch.testing.assert_close(early.state_dict(), wanted.state_dict(), atol=0, rtol=0)
            self.assertTrue(any(not torch.equal(p,q) for p,q in
                                zip(early.parameters(), late.parameters(), strict=True)))
            self.assertEqual(int(late.empty(3,12,79).slow.count_nonzero()), 0)
            with shard.open("ab") as f:
                f.write(b"bad")
            with self.assertRaisesRegex(ValueError, "writer shard"):
                load_writer(root)
