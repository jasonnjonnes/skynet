"""Temporary, differentiable edits to the output projection of a regional block."""
import torch
from torch import nn

from .custom import REGIONS


class RegionalBridge(nn.Module):
    """Project each region independently into and out of a small learned matrix."""

    def __init__(self, width, inputs=12, outputs=8, seed=493):
        super().__init__()
        self.width, self.inputs, self.outputs = width, inputs, outputs
        d, remainder = divmod(width, len(REGIONS))
        if remainder or min(inputs, outputs) < 1 or max(inputs, outputs) > d:
            raise ValueError("Input and output ranks must fit each equal-width region")
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for name, rank in (("input_basis", inputs), ("output_basis", outputs)):
            raw = torch.randn(len(REGIONS), d, rank, generator=rng, device="cpu", dtype=torch.float64)
            q, r = torch.linalg.qr(raw, mode="reduced")
            basis = q * r.diagonal(dim1=-2, dim2=-1).sign()[:, None, :]
            self.register_buffer(name, basis.float().contiguous())

    @classmethod
    def from_model(cls, model, **options):
        return cls(model.config.width, **options).to(device=model.tokens.weight.device)

    def _project(self, x, basis):
        if x.ndim != 3 or x.shape[-1] != self.width:
            raise ValueError("Expected [batch, tokens, model width]")
        regions = x.unflatten(-1, (len(REGIONS), -1))
        return torch.einsum("btrd,rdk->btrk", regions, basis.to(x))

    def features(self, mixed):
        """Return [batch, tokens, regions, inputs] before the residual edit."""
        return self._project(mixed, self.input_basis)

    def decode(self, residual):
        """Recover output coordinates from the injected residual before regional exchange."""
        return self._project(residual, self.output_basis)

    def core_edits(self, matrices, layer, scale=1.):
        """Create an observe() argument retaining gradients to the caller's matrices."""
        if type(layer) is not int or layer < 0:
            raise ValueError("Use a nonnegative block index for core_edits")
        if (matrices.ndim != 4 or matrices.shape[1:] != (len(REGIONS), self.outputs, self.inputs)
                or not matrices.is_floating_point()):
            raise ValueError("Expected floating [batch, regions, outputs, inputs] matrices")
        if isinstance(scale, torch.Tensor):
            scale = scale.to(device=matrices.device)
        else:
            scale = matrices.new_tensor(scale)
        if scale.ndim == 0:
            scale = scale.expand(len(matrices))
        if scale.shape != (len(matrices),):
            raise ValueError("Use a scalar or one scale per batch row")
        return {layer: (_RegionalEdit(self, matrices), scale)}


class _RegionalEdit(nn.Module):
    """One proposal, held outside the frozen core and the bridge state dict."""

    def __init__(self, bridge, matrices):
        super().__init__()
        self.bridge = bridge
        self.matrices = matrices

    def forward(self, mixed):
        if len(mixed) != len(self.matrices) or mixed.device != self.matrices.device:
            raise ValueError("Edit batch and device must match the current observation")
        features = self.bridge.features(mixed).to(dtype=self.matrices.dtype)
        values = torch.einsum("btri,broi->btro", features, self.matrices)
        residual = torch.einsum("btro,rdo->btrd", values, self.bridge.output_basis.to(values))
        return residual.flatten(2)


def capture_mixed(model, token_ids, event, state, *, layer=-1, **observe_options):
    """Run observe once and return (Step, detached input to the chosen block's output)."""
    captured = []

    def capture(module, args):
        handle.remove()
        captured.append(args[0].detach().clone())

    handle = model.blocks[layer].output.register_forward_pre_hook(capture)
    try:
        step = model.observe(token_ids, event, state, **observe_options)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one regional projection input")
    return step, captured[0]
