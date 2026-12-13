from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from serna.two_fact import ROW, texts
from serna.two_fact_audit import FIELDS, WORLDS, banks, cases, evaluate, load_stage, recall, write_stage


class TwoFactAuditTests(unittest.TestCase):
    def setUp(self):
        self.panels = {k: rows[:2] for k, rows in cases().items()}

    def test_panels_match_across_restarts(self):
        first = cases()
        self.assertEqual(tuple(first), ("standard", "nonce", "new_colors", "reversed", "reworded",
                                        "rotate_owners", "rotate_places", "both", "reorder"))
        self.assertTrue(all(len(rows) == 64 for rows in first.values()))
        self.assertEqual(first, cases())
        for variant in (*WORLDS[1:], "reorder"):
            self.assertEqual(texts(first[variant], "questions"), texts(first["standard"], "questions"))

    def test_only_requested_facts_are_encoded_and_weights_round_trip(self):
        with TemporaryDirectory() as directory:
            for field in FIELDS:
                tok = Mock()
                tok.token_to_id.return_value = 0
                tok.encode_batch.side_effect = lambda strings, **kw: [SimpleNamespace(ids=[1]) for _ in strings]
                net = Mock()
                net.write.side_effect = lambda x: x.float().expand(-1, -1, ROW)
                path = Path(directory) / f"{field}.safetensors"
                write_stage(net, tok, self.panels, field, path, "reader", "cpu")
                expected = [[" " + s for s in texts(rows, field)] for rows in self.panels.values()]
                self.assertEqual([call.args[0] for call in tok.encode_batch.call_args_list], expected)
                saved = load_stage(path, self.panels, field, "reader", "cpu")
                self.assertEqual(set(saved), set(self.panels))
                for value in saved.values():
                    torch.testing.assert_close(value, torch.ones(2, 3, ROW))
                with self.assertRaises(ValueError):
                    load_stage(path, self.panels, field, "different-reader", "cpu")
                with self.assertRaises(ValueError):
                    load_stage(path, self.panels, next(f for f in FIELDS if f != field), "reader", "cpu")
                with self.assertRaises(FileExistsError):
                    write_stage(net, tok, self.panels, field, path, "reader", "cpu")

    def test_missing_and_shuffled_banks(self):
        own = torch.arange(2*3*ROW).reshape(2, 3, ROW)
        park = own + 100_000
        memory = banks({"standard": own}, {"standard": park})
        torch.testing.assert_close(memory["standard"], torch.cat((own, park), dim=1))
        torch.testing.assert_close(memory["missing_ownership"], park)
        torch.testing.assert_close(memory["missing_parking"], own)
        torch.testing.assert_close(memory["shuffled"], memory["standard"].flip(0))
        torch.testing.assert_close(memory["shuffled_ownership"], torch.cat((own.flip(0), park), dim=1))
        torch.testing.assert_close(memory["shuffled_parking"], torch.cat((own, park.flip(0)), dim=1))

    def test_query_only_read_and_abstention_baseline(self):
        tok = Mock()
        tok.token_to_id.return_value = 0
        tok.encode_batch.side_effect = lambda strings, **kw: [SimpleNamespace(ids=[1]) for _ in strings]
        tok.decode.return_value = "unknown"
        net = Mock()
        net.read.return_value = (torch.ones(8, 1, 2), torch.ones(8, 1, 2))
        memories = {k: torch.zeros(2, 6, ROW) for k in self.panels}
        results = recall(net, tok, self.panels, memories, "cpu")
        expected = [[" " + s for s in texts(rows, "questions")] for rows in self.panels.values()]
        self.assertEqual([call.args[0] for call in tok.encode_batch.call_args_list], expected)
        self.assertEqual(net.read.call_count, len(memories))
        self.assertEqual(results["counterfactual"]["answers"],
                         dict(n=8, exact=2, positive=0, positives=6, absent=2, complete=0))

    def test_counterfactual_requires_matched_hits_and_order_is_separate(self):
        predictions = {k: (texts(rows, "links"), texts(rows, "answers")) for k, rows in self.panels.items()}
        perfect = evaluate(self.panels, predictions)
        self.assertEqual(perfect["standard"]["one_read"]["positive"], 0)
        self.assertEqual(perfect["counterfactual"]["joint"]["complete"], 2)
        predictions["both"][1][0] = "error"
        predictions["rotate_places"][0][4] = "error"
        predictions["reorder"][1][1] = "error"
        result = evaluate(self.panels, predictions)
        self.assertEqual(result["counterfactual"]["answers"]["exact"], 7)
        self.assertEqual(result["counterfactual"]["answers"]["complete"], 1)
        self.assertEqual(result["counterfactual"]["joint"]["complete"], 0)
        self.assertEqual(result["order"], dict(n=8, answers_changed=1, owners_changed=0))
