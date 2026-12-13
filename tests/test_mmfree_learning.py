"""Verify the temporary projection patch used by the separate MatMul-Free experiment."""

from types import SimpleNamespace
import unittest

try:
    import safetensors
    import tokenizers
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "This test requires the optional neural-model dependencies.")
class MatMulLearningTests(unittest.TestCase):
    def test_patch_is_equivalent_to_a_low_rank_weight_edit_and_disappears_after_use(self):
        from serna.mmfree_learning import CorePort

        torch.manual_seed(7)
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList()
        for _ in range(4):
            layer = torch.nn.Module()
            layer.attn = torch.nn.Module()
            layer.attn.o_proj = torch.nn.Linear(16, 16, bias=False)
            model.model.layers.append(layer)
        core = SimpleNamespace(width=16, layer_count=4, device=torch.device("cpu"), model=model,
                               tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=2))
        port = CorePort(core)
        layer = port.editor.layers[0]
        projection = model.model.layers[layer].attn.o_proj
        bank = port.editor.banks[0]
        values = torch.randn(2, 3, 16)
        with torch.no_grad():
            bank[1].weight.normal_(std=0.02)
            original = projection(values)
            with port.apply(port.editor.edits(torch.tensor([0, -1]))):
                patched = projection(values)
            expected = torch.nn.functional.linear(values[0], projection.weight + bank[1].weight @ bank[0].weight)
            torch.testing.assert_close(patched[0], expected)
            torch.testing.assert_close(patched[1], original[1], rtol=0, atol=0)
            torch.testing.assert_close(projection(values), original, rtol=0, atol=0)
