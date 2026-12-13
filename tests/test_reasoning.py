"""Regression tests for causal review and learned stopping in Serena."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires the custom model environment")
class ReasoningTests(unittest.TestCase):
    def setUp(self):
        from serna.custom import CustomSerena, SerenaConfig
        torch.manual_seed(12)
        self.model = CustomSerena(SerenaConfig.tiny())
        self.ids = torch.tensor([[1, 7, 10], [1, 8, 12]])

    def observe(self, **kwargs):
        return self.model.observe(self.ids, torch.zeros(2, dtype=torch.long),
                                  self.model.initial_state(2), **kwargs)

    def test_stop_at_first_pass_or_revise_without_repeating_writes(self):
        model = self.model.eval()
        head = model.reasoner.continue_head
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(-1)
            baseline = self.observe(max_revisions=0)
            stopped = self.observe()
            self.assertTrue(torch.equal(stopped.hidden, baseline.hidden))
            self.assertEqual(stopped.reasoning.depth.count_nonzero().item(), 0)
            self.assertEqual(len(stopped.reasoning.drafts), 1)
            head.bias.fill_(1)
            writes, blocks = [], []
            hooks = [model.write_gate.register_forward_hook(lambda *_: writes.append(1)),
                     model.blocks[0].register_forward_hook(lambda *_: blocks.append(1))]
            try:
                revised = self.observe()
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertEqual(writes, [1])
            self.assertEqual(blocks, [1])
            self.assertTrue((revised.reasoning.depth == 3).all())
            self.assertFalse(torch.equal(revised.hidden, baseline.hidden))
            self.assertTrue(torch.equal(revised.hidden, revised.reasoning.drafts[-1]))
            self.assertTrue(torch.equal(baseline.state.recurrence, revised.state.recurrence))
            with self.assertRaises(ValueError):
                self.observe(max_revisions=4)

    def test_stopped_positions_cannot_restart(self):
        self.model.eval()
        choices = iter([[1, -1, 1], [-1, 1, 1], [1, 1, -1]])
        def scripted(module, inputs, result):
            return result.new_tensor(next(choices))[None, :, None].expand_as(result)
        hook = self.model.reasoner.continue_head.register_forward_hook(scripted)
        try:
            step = self.observe()
        finally:
            hook.remove()
        self.assertEqual(step.reasoning.depth.tolist(), [[1, 0, 2]] * 2)
        for position, depth in enumerate([1, 0, 2]):
            torch.testing.assert_close(step.hidden[:, position], step.reasoning.drafts[depth][:, position])

    def test_review_reads_prefix_only_and_ignores_padding(self):
        x = torch.randn(1, 5, 48, requires_grad=True)
        valid = torch.tensor([[True, False, True, True, True]])
        out, trace = self.model.reasoner(x, valid, force=True)
        out[0, 2, 0].backward()
        self.assertGreater(x.grad[0, 0].abs().sum().item(), 0)
        self.assertEqual(x.grad[0, 1].count_nonzero().item(), 0)
        self.assertEqual(x.grad[0, 3:].count_nonzero().item(), 0)
        self.assertEqual(trace.depth[0, 1].item(), 0)

    def test_training_supervises_even_unselected_revisions(self):
        from serna.reasoning import continuation_targets
        from serna.language import _logits
        costs = torch.tensor([[1., 1.2, 0.7], [1., 0.999, 1.1], [1., 0.8, 0.9]])
        self.assertEqual(continuation_targets(costs).tolist(), [[1, 1], [0, 0], [1, 0]])
        with torch.no_grad():
            self.model.reasoner.continue_head.bias.fill_(-5)
        y = torch.tensor([[2, 3, 0], [1, 2, 0]])
        _, _, _, loss, trace = _logits(self.model, self.ids, 272, valid=self.ids != 0, targets=y, pad=0)
        self.assertEqual(trace.depth.count_nonzero().item(), 0)
        loss.backward()
        for layer in (self.model.reasoner.continue_head, self.model.reasoner.revise, self.model.reasoner.query):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_pre_loop_checkpoint_preserves_predictions_and_rejects_partial_overlay(self):
        import json
        from dataclasses import asdict
        from serna.custom import CustomSerena
        from serna.custom_io import FORMAT, load_checkpoint
        from serna.language import _apply_language_weights, _trainable

        base = CustomSerena(self.model.config, with_reasoner=False)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = base.state_dict()
            save_file(state, root / "model-001.safetensors")
            (root / "config.json").write_text(json.dumps({"format": FORMAT, "config": asdict(base.config)}))
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": dict.fromkeys(state, "model-001.safetensors")}))
            old = {k: v for k, v in state.items() if _trainable(k)}
            save_file(old, root / "language.safetensors")
            self.model, _ = load_checkpoint(root, "cpu")
            _apply_language_weights(self.model, root)
            self.model.eval()
            ref = self.observe(max_revisions=0)
            self.assertTrue(torch.equal(self.observe().hidden, ref.hidden))
            self.assertFalse(torch.equal(self.observe(force_revisions=True).hidden, ref.hidden))
            old["reasoner.continue_head.bias"] = self.model.reasoner.continue_head.bias
            save_file(old, root / "language.safetensors")
            with self.assertRaises(ValueError):
                _apply_language_weights(self.model, root)
