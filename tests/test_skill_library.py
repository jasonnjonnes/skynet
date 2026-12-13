import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from serna.skill_library import SkillLibrary


class SkillLibraryTests(unittest.TestCase):
    def setUp(self):
        self.space = "checkpoint-01/layer-3/6x8x12"
        self.library = SkillLibrary(self.space)
        self.a, self.b, self.c = torch.eye(3)
        self.weights = torch.arange(6*8*12).float().view(6, 12, 8).transpose(1, 2)

    def test_storage_and_results_are_independent_cpu_snapshots(self):
        key = self.a.clone()
        value = self.weights.clone().requires_grad_()
        self.assertEqual(self.library.store("skill", "a1", key, value), 1)
        key.copy_(self.b)
        with torch.no_grad():
            value.zero_()
        found = self.library.recall("skill", self.a * 37)
        self.assertEqual((found.name, found.version), ("a1", 1))
        self.assertFalse(found.weights.requires_grad)
        self.assertEqual(found.weights.device.type, "cpu")
        self.assertTrue(torch.equal(found.weights, self.weights))
        found.weights.zero_()
        self.assertTrue(torch.equal(self.library.lookup("skill", "a1").weights, self.weights))

    def test_cosine_abstention_and_kind_isolation(self):
        lib = self.library
        self.assertIsNone(lib.recall("memory", self.a))
        lib.store("memory", "same", self.a, self.weights)
        lib.store("skill", "same", self.a, -self.weights)
        self.assertTrue(torch.equal(lib.recall("skill", self.a).weights, -self.weights))
        self.assertIsNone(lib.recall("skill", self.c))
        self.assertIsNone(lib.recall("skill", -self.a))
        lib.store("memory", "near", self.a+.2*self.b, self.weights)
        self.assertIsNone(lib.recall("memory", self.a))
        self.assertEqual(lib.recall("memory", self.a, margin=.01).name, "same")
        lib.store("memory", "tie", self.a, self.weights)
        self.assertIsNone(lib.recall("memory", self.a, margin=0))
        lib.store("skill", "diagonal", self.a + self.b, self.weights)
        exact = lib.recall("skill", 2 * (self.a + self.b), threshold=1.)
        self.assertEqual(exact.name, "diagonal")

    def test_rollback_keeps_revision_ids_and_branch_after_restart(self):
        lib = self.library
        self.assertIsNone(lib.rollback("skill", "id"))
        for version, key in enumerate((self.a, self.b, self.c), 1):
            self.assertEqual(lib.store("skill", "id", key, self.weights+version), version)
        self.assertEqual(lib.rollback("skill", "id").version, 2)
        self.assertIsNone(lib.recall("skill", self.c))
        self.assertEqual(lib.store("skill", "id", self.c, self.weights+4), 4)
        lib.store("memory", "id", self.b, self.weights)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "slots.safetensors"
            lib.save(path)
            with self.assertRaises(FileExistsError):
                lib.save(path)
            with self.assertRaises(ValueError):
                SkillLibrary.load(path, self.space + "/different-layer")
            restored = SkillLibrary.load(path, self.space)
        self.assertEqual(restored.recall("skill", self.c).version, 4)
        previous = restored.rollback("skill", "id")
        self.assertEqual(previous.version, 2)
        self.assertTrue(torch.equal(previous.weights, self.weights+2))
        self.assertEqual(restored.recall("skill", self.b).version, 2)
        self.assertEqual(restored.rollback("skill", "id").version, 1)
        self.assertIsNone(restored.rollback("skill", "id"))
        self.assertEqual(restored.lookup("skill", "id").version, 1)
        self.assertEqual(restored.store("skill", "id", self.a, self.weights), 5)
        self.assertEqual(restored.lookup("memory", "id").version, 1)

    def test_empty_and_structured_library_round_trip(self):
        with TemporaryDirectory() as folder:
            empty, populated = (Path(folder) / f"{name}.safetensors" for name in ("empty", "full"))
            self.library.save(empty)
            lib = SkillLibrary.load(empty, self.space)
            self.assertIsNone(lib.lookup("memory", "new"))
            weights = torch.ones(24, 12, 79, dtype=torch.bfloat16)
            lib.store("memory", "acc1", self.a.double(), weights)
            lib.save(populated)
            got = SkillLibrary.load(populated, self.space).recall("memory", self.a)
            self.assertEqual(got.weights.dtype, weights.dtype)
            self.assertTrue(torch.equal(got.weights, weights))

    def test_incompatible_or_malformed_writes_leave_the_slot_unchanged(self):
        lib = self.library
        lib.store("memory", "ok", self.a, self.weights)
        for key in (self.a*0, self.a*float("nan"), self.a[None], self.a.long(), self.a[:2]):
            with self.assertRaises(ValueError):
                lib.store("memory", "ok", key, self.weights)
        for w in (self.weights[:1], self.weights[0], self.weights.half(), self.weights.long(),
                  self.weights + float("inf")):
            with self.assertRaises(ValueError):
                lib.store("memory", "ok", self.a, w)
        for kind, name in (("other", "ok"), ("skill", ""), ("memory", "raw lesson text")):
            with self.assertRaises(ValueError):
                lib.store(kind, name, self.a, self.weights)
        self.assertEqual(lib.lookup("memory", "ok").version, 1)

    def test_invalid_serialized_entries_are_rejected(self):
        self.library.store("skill", "s1", self.a, self.weights)
        with TemporaryDirectory() as folder:
            good, bad = (Path(folder) / name for name in ("good", "bad"))
            self.library.save(good)
            with safe_open(good, framework="pt", device="cpu") as source:
                meta = source.metadata()
                tensors = {k: source.get_tensor(k) for k in source.keys()}
            self.assertNotIn(self.space, str(meta))
            for slot in (["other", "s1", 1, [0]], ["skill", "s1", 0, [0]],
                         ["skill", "s1", 1, [1]], ["skill", "s1", True, [0]]):
                save_file(tensors, bad, metadata=dict(meta, slots=json.dumps([slot])))
                with self.assertRaises(ValueError):
                    SkillLibrary.load(bad, self.space)
            for key, value in (("keys", torch.zeros_like(tensors["keys"])),
                               ("weights", tensors["weights"] * float("nan")),
                               ("weights", tensors["weights"][:, :2].contiguous()),
                               ("weights", tensors["weights"].long())):
                save_file({**tensors, key: value}, bad, metadata=meta)
                with self.assertRaises(ValueError):
                    SkillLibrary.load(bad, self.space)
