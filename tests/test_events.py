import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from serna.custom import CustomSerena, SerenaConfig
from serna.events import consecutive
from serna.learning import LanguageUpdate
from serna.language import _apply_language_weights, _trainable, _transition, train_language


class EventLearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(391)
        torch.set_num_threads(2)
        self.model = CustomSerena(SerenaConfig.tiny())
        self.x = torch.randint(1, 100, (2, 17))

    def test_causal_independent_streams_and_no_state_between_batches(self):
        def read(x):
            return consecutive(self.model, x, x.ne(0), 6)
        first = read(self.x)
        self.assertEqual(first.transitions, 4)
        other = self.x.clone()
        other[0, 8:] = 107
        other[1] = 110
        changed = read(other)
        # Changing recruitment changes matrix batch sizes and FP32 rounding.
        # Check exact zero derivatives to future and other-example inputs too.
        torch.testing.assert_close(first.hidden[0, :8], changed.hidden[0, :8], rtol=1e-5, atol=2e-5)
        grad, = torch.autograd.grad(changed.hidden[0, 7, 0], self.model.tokens.weight)
        self.assertEqual(int(grad[[107, 110]].count_nonzero()), 0)
        self.assertGreater(int(grad[self.x[0, :6]].count_nonzero()), 0)
        alone = read(self.x[:1])
        torch.testing.assert_close(first.hidden[:1], alone.hidden, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(read(self.x).hidden, first.hidden, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(first.prediction_error))
        self.assertEqual(first.reasoning.depth.shape, self.x.shape)

    def test_padding_does_not_supply_a_transition_or_change_the_target(self):
        x = self.x[:, :10].clone()
        x[1, 6:] = 0
        short = consecutive(self.model, x, x.ne(0), 6)
        padded = torch.nn.functional.pad(x, (0, 8))
        long = consecutive(self.model, padded, padded.ne(0), 6)
        self.assertEqual(long.transitions, 1)
        torch.testing.assert_close(long.prediction_error, short.prediction_error)
        torch.testing.assert_close(long.hidden[:, :10][x.ne(0)], short.hidden[x.ne(0)], atol=2e-5, rtol=1e-5)
        self.assertTrue(torch.isfinite(long.regulation))

    def test_later_token_loss_alone_reaches_earlier_prediction_and_writer(self):
        seq = consecutive(self.model, self.x, self.x.ne(0), 9)
        loss = torch.nn.functional.cross_entropy(self.model.speech_logits(seq.hidden[:, -1], 100),
                                                  torch.tensor([7, 24]))
        loss.backward()
        for module in ("reconsider", "predictor", "core_to_subconscious", "consolidate",
                       "context_input", "prediction_input"):
            grads = [p.grad for p in getattr(self.model, module).parameters() if p.grad is not None]
            self.assertTrue(grads and any(g.abs().sum() > 0 for g in grads), module)

    def test_old_overlay_and_strict_transition_reload(self):
        before = copy.deepcopy(self.model)
        old = {k: p for k, p in self.model.named_parameters() if _trainable(k) and not _transition(k)}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            save_file(old, path / "language.safetensors")
            _apply_language_weights(before, path)
            learn = LanguageUpdate(self.model, .001, event_length=8, groups=0, vocabulary=128)
            learn.update(self.x, self.x.roll(1, 1), 128, 0, "dialogue")
            report = learn.report()["consecutive"]
            self.assertEqual(report["transitions"], 4)
            self.assertTrue(all(n == 1 for n in report["nonzero_gradient_updates"].values()))
            save_file(learn.params, path / "language.safetensors")
            _apply_language_weights(before, path)
            for (name, param), other in zip(self.model.named_parameters(), before.parameters()):
                torch.testing.assert_close(param, other, msg=name)
            partial = dict(learn.params)
            del partial["predictor.0.weight"]
            save_file(partial, path / "language.safetensors")
            with self.assertRaises(ValueError):
                _apply_language_weights(before, path)

    def test_writer_and_language_train_together_then_restore(self):
        from serna.custom_io import initialize, load_checkpoint
        with TemporaryDirectory() as folder:
            root = Path(folder)
            initialize(root / "base", size="tiny", seed=7)
            (root / "train").write_text("Tom found his cat in the garden. The cat ran home.\n")
            (root / "valid").write_text("A bird flew over the field.\n")
            args = dict(length=24, batch_size=2, vocab_size=272, seed=73, device="cpu",
                        learning_rate=.001, evaluation_windows=3, quick_eval=True, writer_every=2,
                        writer_learning_rate=.001, event_length=8, sleep_every=0, steps=3)
            report = train_language(root / "base", root / "train", root / "valid", root / "run", **args)
            events = report["learning"]["consecutive"]
            self.assertEqual(events["updates"], 3)
            self.assertGreater(events["nonzero_gradient_updates"]["consolidate.weight_ih"], 0)
            self.assertEqual(report["writer_training"]["steps"], 1)
            model, _ = load_checkpoint(root / "base", torch.device("cpu"))
            _apply_language_weights(model, root / "run")
            weights = load_file(root / "run" / "writer.safetensors")
            torch.testing.assert_close(weights["consolidate.weight_ih"], model.consolidate.weight_ih)
            with self.assertRaises(ValueError):
                train_language(root / "base", root / "train", root / "valid", root / "bad",
                               **dict(args, event_length=24))
