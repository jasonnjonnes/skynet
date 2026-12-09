import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from serna.mmfree import LocalCheckpoint, MatMulFreeBackend, MatMulFreeCore
from serna.runtime import read_status, run_demo


class MemoryCore:
    """Minimal recurrent core that records the controller and query inputs."""

    def __init__(self):
        self.calls = []

    def restore(self, content):
        return content.decode()

    def snapshot(self, cache):
        return cache.encode()

    def advance(self, text, cache, read_layer=None):
        self.calls.append(("advance", text, cache, read_layer))
        if text.startswith("The station password is "):
            return text.split()[-1].rstrip("."), None
        if read_layer is not None:
            return cache or "", "activation"
        return cache or "", None

    def write(self, proposal, cache):
        self.calls.append(("write", proposal, cache))
        return cache + ":embedding"

    def choose(self, prompt, candidates, cache):
        self.calls.append(("choose", prompt, candidates, cache))
        return cache.split(":")[0] if cache else None


class RecordingController:
    name = "test-controller"
    read_layer = -1

    def propose(self, activation):
        return ("proposal", activation)


class ModelRuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.db = self.directory / "runs.sqlite3"

    def test_controller_observes_only_distraction_and_writes_into_resumed_state(self):
        first_core = MemoryCore()
        first = MatMulFreeBackend(first_core, "checkpoint", RecordingController())
        run_demo(self.db, "carry", first, episodes=1, steps=1)
        cue = first_core.calls[0][1].split()[-1].rstrip(".")
        self.assertIsNone(first_core.calls[0][3])

        resumed_core = MemoryCore()
        resumed = MatMulFreeBackend(resumed_core, "checkpoint", RecordingController())
        run_demo(self.db, "carry", resumed, steps=1)
        self.assertEqual(resumed_core.calls, [
            ("advance", "\nA bell rings in the hallway.", cue, -1),
            ("write", ("proposal", "activation"), cue),
        ])

        final_core = MemoryCore()
        final = MatMulFreeBackend(final_core, "checkpoint", RecordingController())
        report = run_demo(self.db, "carry", final, steps=1)
        self.assertEqual(report["correct"], 1)
        self.assertEqual(final_core.calls, [
            ("choose", "\nThe station password is", ("amber", "cedar", "flint", "maple"), cue + ":embedding"),
        ])

    def test_reset_condition_clears_the_model_state_before_distraction(self):
        core = MemoryCore()
        backend = MatMulFreeBackend(core, "checkpoint")
        report = run_demo(self.db, "reset", backend, episodes=1, steps=3, condition="reset")
        self.assertEqual(report["correct"], 0)
        self.assertIsNone(core.calls[1][2])
        self.assertIsNone(core.calls[2][3])

    def test_run_refuses_a_different_checkpoint_or_controller(self):
        run_demo(self.db, "fixed", MatMulFreeBackend(MemoryCore(), "old"), steps=1)
        for backend in (MatMulFreeBackend(MemoryCore(), "new"),
                        MatMulFreeBackend(MemoryCore(), "old", RecordingController())):
            with self.assertRaisesRegex(ValueError, "already has backend"):
                run_demo(self.db, "fixed", backend, steps=1)
        self.assertEqual(read_status(self.db, "fixed")["steps_completed"], 1)

    def test_weight_fingerprint_includes_shards_and_tokenizer(self):
        (self.directory / "config.json").write_text(json.dumps({
            "model_type": "hgrn_bit", "num_hidden_layers": 32, "hidden_size": 2560,
            "num_heads": 1, "expand_ratio": 1, "use_short_conv": False,
        }), encoding="utf-8")
        (self.directory / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"tensor": "shard.safetensors"},
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing local Safetensors shard"):
            LocalCheckpoint(self.directory)
        shard = self.directory / "shard.safetensors"
        shard.write_bytes(b"first")
        tokenizer = self.directory / "tokenizer.json"
        tokenizer.write_bytes(b"tokens")
        checkpoint = LocalCheckpoint(self.directory)
        first = checkpoint.fingerprint()
        tokenizer.write_bytes(b"changed tokens")
        second = checkpoint.fingerprint()
        self.assertNotEqual(first, second)
        shard.write_bytes(b"other")
        self.assertNotEqual(second, checkpoint.fingerprint())


try:
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load, save
except ImportError:
    torch = None


@unittest.skipIf(torch is None or find_spec("numpy") is None, "PyTorch, NumPy, and Safetensors are optional")
class TensorCoreTests(unittest.TestCase):
    def setUp(self):
        self.core = MatMulFreeCore.__new__(MatMulFreeCore)
        self.core.torch = torch
        self.core.device = torch.device("cpu")
        self.core.width = 2
        self.core.layer_count = 1
        self.core.serialize = save
        self.core.deserialize = load
        self.core.serialization_error = SafetensorError
        token_ids = {"Query": [1], "Query amber": [1, 2], "Query maple": [1, 2, 3], "Query cedar": [1, 4, 5]}
        self.core.tokenizer = SimpleNamespace(
            bos_token_id=0,
            encode=lambda text, **kwargs: token_ids[text],
        )
        self.starts = []

        def mutating_model(input_ids=None, inputs_embeds=None, past_key_values=None, **kwargs):
            cache = past_key_values if past_key_values is not None else self.cache()
            self.starts.append(cache[0][0][0, 0, 0].item())
            length = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
            cache[0][0].add_(length)
            logits = torch.zeros((1, length, 6))
            if input_ids is not None and input_ids[0, -1] == 2:
                logits[0, -1, 3] = 8
            if input_ids is not None and input_ids[0, -1] == 4:
                logits[0, -1, 5] = 12
            hidden = torch.ones((1, length, self.core.width), dtype=torch.bfloat16)
            return SimpleNamespace(past_key_values=cache, logits=logits, hidden_states=(hidden, hidden))

        self.core.model = mutating_model

    def cache(self):
        return ((torch.zeros((1, 1, self.core.width), dtype=torch.bfloat16),),)

    def test_multitoken_candidates_score_independently_of_branch_order(self):
        choices = ("maple", "cedar")
        self.assertEqual(self.core.choose("Query", choices, self.cache()), "cedar")
        self.assertEqual(self.starts, [0, 1, 1])
        self.starts.clear()
        self.assertEqual(self.core.choose("Query", choices[::-1], self.cache()), "cedar")
        self.assertEqual(self.starts, [0, 1, 1])

    def test_candidate_scores_are_normalized_for_different_token_counts(self):
        self.assertEqual(self.core.choose("Query", ("amber", "maple"), self.cache()), "maple")

    def test_snapshot_round_trip_and_embedding_write(self):
        cache, activation = self.core.advance("Query", None, read_layer=-1)
        snapshot = self.core.snapshot(cache)
        restored = self.core.restore(snapshot)
        self.assertEqual(activation.shape, (1, 1, 2))
        self.assertTrue(torch.equal(cache[0][0], restored[0][0]))
        advanced = self.core.write(activation.new_zeros(activation.shape), restored)
        self.assertEqual(advanced[0][0][0, 0, 0].item(), 3)
        self.assertTrue(torch.equal(cache[0][0], self.core.restore(snapshot)[0][0]))
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            self.core.restore(b"invalid")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.core.write(torch.full((1, 1, 2), float("nan")), restored)
