from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch

from serna.base_reader import BaseReader
from serna.custom import CustomSerena, SerenaConfig
from serna.learned_scope import AssociationReader
from serna.online_association import OnlineAssociation


class BaseReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        words = "<bos> <pad> <unk> rose lily is in the garden by lake".split()
        self.tok = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), "<unk>"))
        self.tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            self.core = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
            width = self.core.config.width
            self.source = OnlineAssociation(torch.randn(width), AssociationReader(width))
        self.reader = BaseReader(self.core, self.tok, self.source.state_dict())
        self.row = ("rose", "rose is in the garden", "lily by the lake")
        self.reverse = (self.row[0], self.row[2], self.row[1])

    def test_native_read_equivalence_on_shared_core_with_no_writes(self):
        self.assertIs(self.reader.core, self.core)
        self.assertIs(self.reader.tokenizer, self.tok)
        before = {k: v.clone() for k, v in self.core.state_dict().items()}
        original = self.reader.state_dict()
        rows = [self.row, self.reverse, ("lily", *self.row[1:])]
        with redirect_stdout(io.StringIO()):
            _, scores = self.source.read(self.core, self.tok, rows)
        choices = self.reader.read_many(rows)
        torch.testing.assert_close(torch.tensor([r.score for r in choices]), scores)
        self.assertTrue(all(r.choice == 0 and not r.calibrated for r in choices))
        torch.testing.assert_close(self.core.state_dict(), before, rtol=0, atol=0)
        torch.testing.assert_close(self.reader.state_dict(), original, rtol=0, atol=0)

    def test_native_only_import_delayed_feedback_reload_and_reset(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = {"7.native." + k: v for k, v in self.source.reader.state_dict().items()}
            data["7.native.center"] = self.source.center
            data["19.native.center"] = torch.full_like(self.source.center, float("nan"))
            data["7.random.unrelated"] = torch.ones(2)
            save_file(data, root / "readers.safetensors")
            live = BaseReader.from_run(self.core, self.tok, root)
            initial = live.state_dict()
            torch.testing.assert_close(initial, self.source.state_dict())
            guess = live.read(*self.row)
            self.assertGreater(abs(guess.score), 1e-6)
            live.read(*self.reverse)
            live.feedback(guess, reward=0)
            a, b = live.read_many([self.row, self.reverse])
            self.assertEqual((a.choice, b.choice), (1, 0))
            self.assertTrue(a.calibrated and b.calibrated)
            path = root / "live.safetensors"
            save_file(live.state_dict(), path)
            fresh = BaseReader(self.core, self.tok, load_file(path))
            self.assertEqual(fresh.read_many([self.row, self.reverse]), [a, b])
            fresh.reset()
            torch.testing.assert_close(fresh.state_dict(), initial, atol=0, rtol=0)
            fresh.feedback(fresh.read(*self.row), reward=1)
            self.assertEqual(fresh.read(*self.reverse).choice, 1)
            self.assertEqual(live.read(*self.reverse).choice, 0)

    def test_bad_inputs_and_bad_snapshots_rejected(self):
        before = self.reader.state_dict()
        for rows in ([], ["abc"], [("rose", " ", "lily")], [("rose", "lily")]):
            with self.assertRaises(ValueError):
                self.reader.read_many(rows)
        guess = self.reader.read(*self.row)
        for reward in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                self.reader.feedback(guess, reward)
        torch.testing.assert_close(self.reader.state_dict(), before)
        for key, value in (("center", torch.zeros(7)), ("precision", torch.tensor(0.)),
                           ("evidence", torch.tensor(float("inf"))), ("extra", torch.ones(2))):
            with self.assertRaises(ValueError):
                BaseReader(self.core, self.tok, {**before, key: value})
        del before["reader.scale"]
        with self.assertRaises(ValueError):
            BaseReader(self.core, self.tok, before)
