"""Sparse, reversible proposals to fold one consolidated adapter into the core.

No approval policy lives here. A preview temporarily changes the model itself,
so the caller must reserve it for the duration of a trial.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save

from .custom import CustomSerena, REGIONS


ALLOWED_REGIONS = ("language", "memory", "reasoning", "prediction")
MAX_CHANGE = .002
_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _bound(value):
    if type(value) not in (float, int) or not 0 < value <= MAX_CHANGE:
        raise ValueError(f"Expected a positive change bound at most {MAX_CHANGE}")


def _projection(model, layer, width):
    if (not isinstance(model, CustomSerena) or type(layer) is not int
            or not 0 <= layer < len(model.blocks) or model.config.width != width):
        raise ValueError("Incompatible regional model or layer")
    weight = model.blocks[layer].output.weight
    if weight.shape != (width, width) or weight.dtype not in _DTYPES or weight.is_meta:
        raise ValueError("Expected a materialized square regional projection")
    return weight


@dataclass(frozen=True)
class CorePatch:
    layer: int
    width: int
    rows: torch.Tensor
    cols: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    max_change: float

    @property
    def size(self):
        return self.rows.numel()

    def __post_init__(self):
        self._validate()

    def _validate(self):
        _bound(self.max_change)
        if (type(self.layer) is not int or self.layer < 0 or type(self.width) is not int
                or self.width < len(REGIONS) or self.width % len(REGIONS)):
            raise ValueError("Invalid layer or regional width")
        vectors = self.rows, self.cols, self.before, self.after
        if any(v.device.type != "cpu" or v.ndim != 1 or v.shape != self.rows.shape for v in vectors):
            raise ValueError("Expected matching CPU vectors")
        if self.rows.dtype != torch.long or self.cols.dtype != torch.long:
            raise ValueError("Expected integer coordinates")
        if self.before.dtype != self.after.dtype or self.before.dtype not in _DTYPES:
            raise ValueError("Incompatible projection dtypes")
        indices = torch.stack((self.rows, self.cols), dim=1)
        if ((indices < 0).any() or (indices >= self.width).any()
                or indices.unique(dim=0).size(0) != self.size):
            raise ValueError("Out-of-range or repeated weight coordinates")
        region = indices // (self.width // len(REGIONS))
        allowed = torch.tensor([REGIONS.index(name) for name in ALLOWED_REGIONS])
        if (region[:, 0] != region[:, 1]).any() or not torch.isin(region[:, 0], allowed).all():
            raise ValueError("Forbidden region or cross-region coordinate")
        shift = (self.after.double() - self.before.double()).abs()
        if not ((shift > 0) & (shift <= self.max_change)).all():
            raise ValueError("Weights must have a finite, bounded, nonzero change")

    def _targets(self, model, reverse):
        # A frozen dataclass does not prevent the underlying tensors from
        # being modified. Check again before touching any model parameter.
        self._validate()
        weight = _projection(model, self.layer, self.width)
        if weight.dtype != self.before.dtype:
            raise ValueError("Projection dtype changed")
        # The rollback indices must survive even if the original CPU tensors
        # are changed by the caller while inside a preview.
        coords = self.rows.to(weight.device, copy=True), self.cols.to(weight.device, copy=True)
        expected, desired = (self.after, self.before) if reverse else (self.before, self.after)
        prior = weight[coords]
        if not torch.equal(prior, expected.to(weight.device)):
            raise ValueError("Stale core patch: addressed weights changed")
        return weight, coords, prior, desired.to(weight.device)

    @torch.no_grad()
    def apply(self, model):
        weight, coords, _, desired = self._targets(model, False)
        if self.size:
            weight[coords] = desired

    @torch.no_grad()
    def undo(self, model):
        weight, coords, _, desired = self._targets(model, True)
        if self.size:
            weight[coords] = desired

    @contextmanager
    def preview(self, model):
        """Always restore the exact addressed bytes, even if the trial raises."""
        with torch.no_grad():
            weight, coords, prior, desired = self._targets(model, False)
            try:
                if self.size:
                    weight[coords] = desired
                yield model
            finally:
                if prior.numel():
                    weight[coords] = prior

    def save(self, path):
        self._validate()
        data = save(dict(version=torch.tensor(1), layer=torch.tensor(self.layer),
                         width=torch.tensor(self.width), rows=self.rows, cols=self.cols,
                         before=self.before, after=self.after,
                         max_change=torch.tensor(self.max_change, dtype=torch.float64)))
        with Path(path).open("xb") as out:
            out.write(data)

    @classmethod
    def load(cls, path):
        fields = load_file(path, device="cpu")
        if set(fields) != {"version", "layer", "width", "max_change", "rows", "cols", "before", "after"}:
            raise ValueError("Invalid core patch layout")
        for key in ("version", "layer", "width", "max_change"):
            expected = torch.float64 if key == "max_change" else torch.long
            if fields[key].ndim or fields[key].dtype != expected:
                raise ValueError(f"Invalid core patch {key}")
            fields[key] = fields[key].item()
        if fields.pop("version") != 1:
            raise ValueError("Unknown core patch version")
        return cls(**fields)


def _sparse_values(block, requested, count, limit):
    before = block.detach().cpu().flatten()
    delta = requested.cpu().flatten().double()
    if not (torch.isfinite(before).all() and torch.isfinite(delta).all()):
        raise ValueError("Nonfinite projection or residual")
    target = before.double() + delta.clamp(-limit, limit)
    after = target.to(before.dtype)
    # BF16 rounding can exceed the allowed change. Step back toward the
    # original before ranking, omitting all proposals that round away.
    outside = (after.double() - before.double()).abs() > limit
    after[outside] = torch.nextafter(after[outside], before[outside])
    effective = (after.double() - before.double()).abs()
    ids = torch.where((effective > 0) & (effective <= limit))[0]
    ids = ids[delta[ids].abs().argsort(descending=True, stable=True)]
    ids = ids[effective[ids].argsort(descending=True, stable=True)[:count]]
    return ids, before[ids], after[ids]


@torch.no_grad()
def propose_core(system, memory, regions, *, per_region=128, max_change=MAX_CHANGE):
    """Materialize the diagonal regional residual using only slow weights."""
    _bound(max_change)
    names = (regions,) if isinstance(regions, str) else tuple(regions)
    if not names or any(r not in ALLOWED_REGIONS for r in names) or len(set(names)) != len(names):
        raise ValueError("Choose distinct, writable regions")
    if type(per_region) is not int or per_region < 1:
        raise ValueError("Expected a positive weight budget per region")
    bridge, layer = system.bridge, system.layer
    weight = _projection(system.model, layer, bridge.width)
    slow = memory.slow
    if (slow.shape != (len(REGIONS), bridge.outputs, bridge.inputs)
            or slow.device != weight.device or not slow.is_floating_point() or not slow.isfinite().all()):
        raise ValueError("Expected one finite consolidated context")
    d = bridge.width // len(REGIONS)
    with torch.autocast(device_type=weight.device.type, enabled=False):
        # The adapter is linear and independent per region. Feeding all
        # regions the same identity recovers each W_delta.T in one call,
        # with precisely the live norm bound and scale applied by edits().
        adapter, scale = system.edits(memory.reset_to_slow())[layer]
        identity = torch.eye(d, device=weight.device, dtype=torch.float32).repeat(1, len(REGIONS))
        residual = (adapter(identity[None])[0] * scale[0]).unflatten(1, (len(REGIONS), d))
    parts = []
    for name in names:
        i = REGIONS.index(name)
        start = i * d
        block = weight[start:start+d, start:start+d]
        ids, before, after = _sparse_values(block, residual[:, i, :].T, per_region, max_change)
        parts.append((start + ids // d, start + ids % d, before, after))
    return CorePatch(layer, bridge.width, *(torch.cat(group) for group in zip(*parts)), max_change)
