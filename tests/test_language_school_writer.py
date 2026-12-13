"""Exercise native classroom writes and delayed replay on a tiny CPU core."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from serna import language_school_writer as school
from serna.custom import CustomSerena, METAPLASTIC, REGIONS, SerenaConfig
from serna.language import _logits
from serna.neural_verifier import NeuralVerifier
from serna.verification import EditVerifier


def snapshot(module):
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def changes(module, before):
    return {k: int((v != before[k]).sum()) for k, v in module.named_parameters()
            if not torch.equal(v, before[k])}


class SchoolWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(936)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier(writer_architecture=METAPLASTIC)
            core.native_writer.expand(32)
            core.native_writer.uncapped = True
            self.verifier = NeuralVerifier(EditVerifier(), width=32).eval().requires_grad_(False)
        core.verifier = self.verifier.edit
        self.core = core.eval().requires_grad_(False)
        for block in core.blocks:
            block.skills.bfloat16()  # Exercise rounded writes to the packed banks.
        core.enable_batched()
        net = SimpleNamespace(writer=core.native_writer, verifier=self.verifier)
        self.vocab = 64
        base = SimpleNamespace(core=core, net=net, system=SimpleNamespace(vocabulary=self.vocab))
        self.room = school.Classroom(base)
        self.ids = torch.tensor([1,2,3,4,5,6,7,8,9,4,5,2,4,7,5,6,12])
        self.next_ids = self.ids.clone()
        self.next_ids[6] = 21

    def test_awake_native_changes_match_measured_counts_without_autograd(self):
        regions = len(REGIONS)
        writer, verifier = snapshot(self.room.writer), snapshot(self.verifier)
        for layer, block in enumerate(self.core.blocks):
            ids = (self.ids, self.next_ids)[layer]
            before = snapshot(self.core)
            up, down = block.bank_in.clone(), block.bank_out.clone()
            with patch("torch.autograd.backward", side_effect=AssertionError("awake backward")), \
                 patch("torch.autograd.grad", side_effect=AssertionError("awake gradients")), \
                 patch.object(school, "update_groups", wraps=school.update_groups) as update:
                report, trace = self.room.lesson(ids, 5, 8, layer)
            self.assertTrue(all(not v.requires_grad for v in vars(trace).values()))
            self.assertEqual(report["layer"], layer)
            allowed = ("tokens.weight", f"blocks.{layer}.output.weight", f"blocks.{layer}.skills.")
            changed = changes(self.core, before)
            self.assertTrue(all(name.startswith(allowed) for name in changed))
            self.assertEqual(changed["tokens.weight"], report["token_changes"])
            self.assertTrue(torch.equal(trace.table, before["tokens.weight"][:self.vocab]))
            self.assertTrue(torch.equal(before["tokens.weight"][self.vocab:],
                                        self.core.tokens.weight[self.vocab:]))
            self.assertFalse(torch.equal(trace.hidden @ trace.table.T, trace.hidden @ self.room.table.T))

            # Only corresponding regional tiles of the visited projection are eligible.
            diff = block.output.weight != before[f"blocks.{layer}.output.weight"]
            d = diff.size(0) // regions
            tiles = diff.reshape(regions, d, regions, d).sum((1, 3))
            self.assertEqual(tiles.diagonal().tolist(), report["projection"])
            self.assertTrue((tiles.diagonal() > 0).all())
            self.assertEqual(tiles.sum(), tiles.diagonal().sum())

            # Measure both bank tensors, including rounding. Silent groups must not drift.
            fired = update.call_args.args[2].flatten() > 0
            counts = torch.zeros_like(fired, dtype=torch.long)
            for bank, old, index in ((block.bank_in, up, 0), (block.bank_out, down, 2)):
                delta = (bank != old).sum((1, 2))
                self.assertGreater(delta.sum(), 0)
                self.assertFalse(delta[~fired].any())
                counts += delta
                for i, unit in enumerate(block.skills):
                    self.assertEqual(unit[index].weight.data_ptr(), bank[i].data_ptr())
            self.assertEqual(counts.reshape(regions, -1).tolist(), report["groups"])
        self.assertFalse(changes(self.room.writer, writer))
        self.assertFalse(changes(self.verifier, verifier))

    def test_answer_forecast_precedes_feedback_and_uses_the_correct_positions(self):
        original = snapshot(self.core)
        # Predict each answer token independently before presenting the teacher's continuation.
        logits = torch.stack([_logits(self.core, self.ids[None, :i], self.vocab)[0, -1]
                              for i in range(5, 8)])
        report, trace = self.room.lesson(self.ids, 5, 8, 0, response_ok=False)
        self.assertEqual(report["answer_tokens"], 3)
        self.assertAlmostEqual(report["answer_loss"], float(F.cross_entropy(logits, self.ids[5:8])),
                               places=5)
        torch.testing.assert_close(trace.hits[4:7], (logits.argmax(-1) == self.ids[5:8]).float())
        self.assertEqual(trace.emphasis.tolist(), [.25]*4 + [1.]*3 + [.25]*9)
        self.assertEqual(self.room.counts.sum().item(), len(self.ids)-1)
        self.room.reset()
        self.assertFalse(self.room.counts.any())
        self.assertFalse(self.room.monitor.any())
        with torch.no_grad():
            for name, param in self.core.named_parameters():
                param.copy_(original[name])
        _, other = self.room.lesson(self.next_ids, 5, 8, 0, response_ok=True)
        # The changed answer token at position 6 must not affect its own forecast.
        torch.testing.assert_close(trace.features[:6], other.features[:6])
        torch.testing.assert_close(trace.confidence[:6], other.confidence[:6])
        self.assertTrue((other.emphasis[4:7] < trace.emphasis[4:7]).all())
        self.assertTrue(torch.equal(trace.emphasis[7:], other.emphasis[7:]))

    def test_sleep_only_optimizes_writer_and_verifier_token_head(self):
        _, support = self.room.lesson(self.ids, 5, 8, 0)
        _, later = self.room.lesson(self.next_ids, 5, 8, 1)
        before, head = snapshot(self.core), snapshot(self.verifier)
        with self.assertRaises(ValueError):
            self.room.sleep(support, support)
        result = self.room.sleep(support, later)
        self.assertGreater(result["norm"], 0)
        edited = changes(self.core, before)
        self.assertTrue(all(name.startswith("native_writer.") for name in edited))
        self.assertTrue(any(name.startswith("native_writer.expansion.") for name in edited))
        self.assertEqual(sum(edited.values()), result["writer_changed"])
        edited = changes(self.verifier, head)
        self.assertTrue(edited and all(name.startswith("token.") for name in edited))
        self.assertEqual(sum(edited.values()), result["verifier_changed"])
        for module in (self.core, self.verifier):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in module.parameters()))
