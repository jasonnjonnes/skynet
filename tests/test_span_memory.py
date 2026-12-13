import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from safetensors.torch import save_file
from serna.span_audit import load_writer
from serna.try_memory import restore

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from serna.memory_bridge import RecallBridge, generate
from serna.memory_challenge import challenges, REAL_PLACES, NONCE_PLACES
from serna.span_memory import (SpanWriter, curriculum, questions, passages, metrics,
                               unique_passages, LIMIT)
from serna.revision_trial import BLIND_NAMES
from serna.custom import CustomSerena, SerenaConfig


class SpanMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(501)
        cache = {"embedding": torch.randn(128, 80), "observe_projection.weight": torch.randn(96, 80)}
        self.writer = SpanWriter(cache, 0, 2)
        self.tok = Tokenizer(models.WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
                                                "Where": 4, "Then": 5, "is": 6, "?": 7,
                                                "Helen": 8, "went": 9, "to": 10, "the": 11, ".": 12},
                                               unk_token="<unk>"))
        self.tok.pre_tokenizer = pre_tokenizers.Whitespace()

    def test_revisions_match_serial_across_boundary(self):
        x = torch.randint(1, 128, (3, 4, 10))
        for additive in (False, True):
            self.writer.additive = additive
            joint = self.writer.write(x)
            before = self.writer.write(x[:, :2])
            original = before.detach().clone()
            updated = self.writer.write(x[:, 2:], before)
            self.assertEqual(tuple(joint.shape), (3, 8, 128, 128))
            torch.testing.assert_close(before, original)
            torch.testing.assert_close(joint, updated)
            with self.assertRaises(ValueError):
                self.writer.unpack(updated[:, :-1])

    def test_batch_neighbours_cannot_change_memory_or_query(self):
        writer = self.writer.eval()
        x = torch.randint(1, 128, (2, 4, 9))
        query = torch.randint(1, 128, (8, 7))
        first = writer.write(x)
        padded = writer.write(torch.nn.functional.pad(x, (0, 6)))
        torch.testing.assert_close(first, padded)
        torch.testing.assert_close(writer.read(first, query)[0],
                                   writer.read(padded, torch.nn.functional.pad(query, (0, 5)))[0],
                                   atol=1e-4, rtol=1e-4)

    def test_identity_and_gradients(self):
        x = torch.randint(1, 128, (3, 4, 10))
        q = torch.randint(1, 128, (12, 5))
        memory = self.writer.write(x)
        scores, trust = self.writer.read(memory, q)
        individual, _ = self.writer.read(memory.repeat_interleave(4, 0), q)
        torch.testing.assert_close(scores, individual)
        self.assertEqual(scores.shape, (12, LIMIT, 128))
        self.assertTrue(trust.ge(0).all() and trust.le(1).all())
        loss = scores.square().mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.writer.parameters()))
        self.assertGreater(self.writer.context[0].weight.grad.norm().item(), 0)

    def test_file_restore_and_explicit_device(self):
        cache = {"embedding": torch.randn(128, 80), "observe_projection.weight": torch.randn(96, 80)}
        model = SpanWriter(cache, 0, 2).eval()
        with TemporaryDirectory() as path:
            root = Path(path)
            save_file(model.state_dict(), root / "delta-71.safetensors")
            loaded = load_writer(cache, self.tok, torch.device("cpu"), root, "delta-71")
            x = torch.randint(1, 128, (1, 3, 9))
            saved = model.write(x)
            save_file({"matrix": saved}, root / "event.safetensors", metadata={"writer":"a"})
            torch.testing.assert_close(loaded.write(x), restore(root / "event.safetensors", "a"))
            with self.assertRaises(ValueError):
                restore(root / "event.safetensors", "other")

    def test_query_free_encoding(self):
        rows = challenges(n=4)["standard"]
        x = passages(self.tok, unique_passages(rows), "cpu")
        self.assertEqual(x.shape[1], 4)
        q = questions(self.tok, [r.question for r in rows], "cpu")
        self.assertEqual(q.shape[0], 16)
        self.assertEqual(self.writer.read(self.writer.write(x), q)[0].size(0), 16)
        with self.assertRaises(ValueError):
            unique_passages(rows[:-1])

    def test_same_queries_changing_facts(self):
        current = challenges(n=10)["standard"]
        rotated = challenges(n=10, rotate=True)["standard"]
        stale = challenges(n=10, stale=True)["standard"]
        for a, b, c in zip(current, rotated, stale):
            self.assertEqual(a.question, b.question)
            self.assertEqual(a.question, c.question)
            self.assertEqual(a.answers != c.answers, a.family == "revised")
            self.assertEqual(a.answers != b.answers, a.family != "unknown")
        result = metrics(current, [q.answers[0] for q in stale])
        self.assertEqual(result["complete"], 0)
        self.assertEqual(result["exact"], 30)

    def test_curricula_heldout_and_matched(self):
        plain = curriculum()
        varied = curriculum(diverse=True)
        self.assertEqual([r.answers for r in plain], [r.answers for r in varied])
        for data in (plain, varied):
            self.assertFalse(set(q.answers[0] for q in data).intersection(REAL_PLACES + NONCE_PLACES))
            self.assertFalse({word.strip("?,.") for q in data for word in q.question.split()}.intersection(BLIND_NAMES))
            self.assertEqual(len(unique_passages(data)), 2400)

    def test_bridge_preserves_base_and_is_bounded(self):
        model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
        bridge = RecallBridge()
        hidden = torch.randn(2, model.config.width)
        table = model.tokens.weight[:13]
        signal = torch.randn(2, LIMIT, len(table))
        trust = torch.tensor([.5, .5])
        combined, alpha = bridge(hidden, signal[:, 0], trust, table)
        self.assertTrue(((alpha >= 0) & (alpha <= 1)).all())
        self.assertTrue((combined.norm(dim=1) <= hidden.norm(dim=1) + 1e-5).all())
        model.speech_logits(combined, len(table)).sum().backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        prompts = ["Where is Helen?", "Where?"]
        a, amount = generate(model, self.tok, bridge, prompts, (signal, trust))
        b, muted = generate(model, self.tok, bridge, prompts)
        self.assertEqual((len(a), len(b)), (2, 2))
        self.assertGreater(amount, 0)
        self.assertEqual(muted, 0)
