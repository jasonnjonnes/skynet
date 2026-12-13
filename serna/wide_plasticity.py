"""Sparse proposals for the wide GLUs in Serena's regional blocks.

The bridge observes one layer. Reusing its 256-dimensional regional directions
in other layers is a heuristic, not an equivalence between representations.
Any permanent change needs separate behavioral checks outside this module.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import math

from safetensors.torch import load_file, save
import torch

from .core_consolidation import ALLOWED_REGIONS, MAX_CHANGE, _bound, _DTYPES
from .custom import CustomSerena, REGIONS


def _regions(regions):
    names = (regions,) if isinstance(regions, str) else tuple(regions)
    if not names or any(r not in ALLOWED_REGIONS for r in names) or len(set(names)) != len(names):
        raise ValueError("Choose distinct, writable regions")
    return tuple(REGIONS.index(r) for r in names)


def _layout(model):
    if not isinstance(model, CustomSerena):
        raise ValueError("Expected regional Serena")
    c = model.config
    return len(model.blocks), c.width // len(REGIONS), c.skills, c.skill_width


def eligible_count(model, regions):
    """All value, gate and down weights in the selected GLU groups."""
    layers, width, groups, hidden = _layout(model)
    return len(_regions(regions)) * layers * groups * hidden * 3 * width


def _weights(block, group, d, h):
    unit = block.skills[group]
    up, down = unit[0].weight, unit[2].weight
    if (up.shape != (2*h, d) or down.shape != (d, h) or up.is_meta
            or up.dtype not in _DTYPES or down.dtype != up.dtype or up.device != down.device):
        raise ValueError("Incompatible GLU weights")
    if block.batched:
        for param, view in ((up, block.bank_in[group]), (down, block.bank_out[group])):
            if (param.device != view.device or param.data_ptr() != view.data_ptr()
                    or param.shape != view.shape or param.stride() != view.stride()):
                raise ValueError("Packed bank no longer shares the GLU parameters")
    return up, down


def _rows(model, indices, d, h):
    # Three views per hidden neuron. Updating these also updates grouped.pack's
    # non-persistent banks without replacing any parameter or allocating a bank.
    for layer, group, neuron in indices.tolist():
        up, down = _weights(model.blocks[layer], group, d, h)
        yield up[neuron]
        yield up[h + neuron]
        yield down[:, neuron]


def _copy(rows, values):
    for row, value in zip(rows, values.flatten(0, 1).unbind(), strict=True):
        row.copy_(value)


@dataclass(frozen=True)
class WidePatch:
    layout: tuple  # depth, regional width, groups per region, GLU hidden width
    indices: torch.Tensor  # [path, (layer, absolute skill group, hidden neuron)]
    before: torch.Tensor  # [path, (value, gate, down), regional width]
    after: torch.Tensor
    max_change: float

    @property
    def layers(self):
        return tuple(self.indices[:, 0].unique().tolist())

    @property
    def neurons(self):
        return len(self.indices)

    @property
    def size(self):
        return int((self.before != self.after).sum())

    def __post_init__(self):
        self._validate()

    def _validate(self):
        _bound(self.max_change)
        if len(self.layout) != 4 or any(type(n) is not int or n < 1 for n in self.layout):
            raise ValueError("Invalid GLU dimensions")
        depth, d, groups, h = self.layout
        ids = self.indices
        if (ids.ndim != 2 or ids.shape[1] != 3 or ids.dtype != torch.long
                or any(t.device.type != "cpu" for t in (ids, self.before, self.after))
                or self.before.shape != (len(ids), 3, d) or self.after.shape != self.before.shape
                or self.before.dtype not in _DTYPES or self.after.dtype != self.before.dtype):
            raise ValueError("Invalid wide patch tensors")
        allowed = torch.tensor([REGIONS.index(r) for r in ALLOWED_REGIONS])
        if ((ids < 0).any() or (ids[:, 0] >= depth).any() or (ids[:, 2] >= h).any()
                or not torch.isin(ids[:, 1] // groups, allowed).all()
                or len(ids.unique(dim=0)) != len(ids)):
            raise ValueError("Forbidden, duplicate or out-of-range GLU path")
        delta = (self.after.double() - self.before.double()).abs()
        if not (delta <= self.max_change).all() or not delta.flatten(1).any(1).all():
            raise ValueError("Expected finite bounded edits on every selected path")

    @contextmanager
    def _transaction(self, model, *, reverse=False, temporary=False):
        with torch.no_grad():
            self._validate()
            if _layout(model) != self.layout:
                raise ValueError("Wrong regional model layout")
            rows = tuple(_rows(model, self.indices, self.layout[1], self.layout[3]))
            if not rows:
                yield model
                return
            expected, desired = (self.after, self.before) if reverse else (self.before, self.after)
            if any(r.dtype != expected.dtype or r.device != rows[0].device for r in rows):
                raise ValueError("GLU dtype or device mismatch")
            prior = torch.stack(rows).view_as(expected)
            if not torch.equal(prior, expected.to(prior.device)):
                raise ValueError("Stale patch: addressed GLU weights changed")
            rollback = True
            try:
                _copy(rows, desired.to(prior.device))
                yield model
                rollback = temporary
            finally:
                if rollback:
                    _copy(rows, prior)

    def preview(self, model):
        """Use a dedicated model instance while previewing a proposal."""
        return self._transaction(model, temporary=True)

    def apply(self, model):
        with self._transaction(model):
            pass

    def undo(self, model):
        with self._transaction(model, reverse=True):
            pass

    def save(self, path):
        self._validate()
        data = save(dict(layout=torch.tensor((1, *self.layout)), indices=self.indices,
                         before=self.before, after=self.after,
                         max_change=torch.tensor(self.max_change, dtype=torch.float64)))
        with Path(path).open("xb") as out:
            out.write(data)

    @classmethod
    def load(cls, path):
        fields = load_file(path, device="cpu")
        if set(fields) != {"layout", "indices", "max_change", "before", "after"}:
            raise ValueError("Invalid wide patch keys")
        layout, bound = fields.pop("layout"), fields.pop("max_change")
        if (layout.dtype != torch.long or layout.shape != (5,) or layout[0] != 1
                or bound.ndim or bound.dtype != torch.float64):
            raise ValueError("Invalid wide patch version or layout")
        return cls(tuple(layout[1:].tolist()), **fields, max_change=bound.item())


def _directions(system, memory, sites, d):
    # SVD only on the small consolidated matrices. Their left/right singular
    # vectors map to distinct output/input bases in the regional bridge.
    b = system.bridge
    if (memory.slow.shape != (len(REGIONS), b.outputs, b.inputs) or b.width != d*len(REGIONS)
            or not memory.slow.is_floating_point() or not memory.slow.isfinite().all()):
        raise ValueError("Expected one finite consolidated context")
    adapter, scale = system.edits(memory.reset_to_slow())[system.layer]
    matrices = (adapter.matrices[0] * scale[0]).cpu().double()
    for r in sites:
        if not matrices[r].count_nonzero():
            continue
        u, s, vt = torch.linalg.svd(matrices[r], full_matrices=False)
        x = b.input_basis[r].cpu().double() @ vt[0]
        y = b.output_basis[r].cpu().double() @ u[:, 0]
        if not (x.isfinite().all() and y.isfinite().all()):
            raise ValueError("Nonfinite bridge direction")
        # A GLU responds differently to opposite signs of an input.
        sign = x[x.abs().argmax()].sign()
        yield r, x * sign, y * sign, float(s[0])


def _score(block, start, groups, d, h, x, y):
    # Project all hidden units in each group without copying any weight bank.
    units = [_weights(block, i, d, h) for i in range(start, start+groups)]
    a = (x * math.sqrt(d)).to(units[0][0])
    b = y.to(units[0][0])
    if block.batched:
        sl = slice(start, start + groups)
        up = (block.bank_in[sl].view(-1, d) @ a).view(groups, 2*h)
        down = torch.bmm(b.view(1, 1, d).expand(groups, 1, d), block.bank_out[sl]).squeeze(1)
    else:
        up = torch.stack([w @ a for w, _ in units])
        down = torch.stack([v.T @ b for _, v in units])
    value, gate = up.float().chunk(2, -1)
    opened = gate.sigmoid()
    alignment = value * opened * down.float()
    return alignment.flatten(), value.flatten(), opened.flatten(), down.flatten().float()


@torch.no_grad()
def propose_wide(system, memory, regions, *, per_layer=2, max_change=MAX_CHANGE):
    """Select up to per_layer aligned GLU neurons per layer and selected region."""
    _bound(max_change)
    if type(per_layer) is not int or per_layer < 1:
        raise ValueError("Expected a positive neuron budget")
    sites = _regions(regions)
    model = system.model
    depth, d, groups, h = layout = _layout(model)
    indices, shifts = [], []
    with torch.autocast(device_type=model.tokens.weight.device.type, enabled=False):
        for r, x, y, gain in _directions(system, memory, sites, d):
            start = r * groups
            for layer, block in enumerate(model.blocks):
                score, a, gate, c = _score(block, start, groups, d, h, x, y)
                best, chosen = score.topk(min(per_layer, len(score)))
                if not best.isfinite().all():
                    raise ValueError("Nonfinite GLU score")
                ids = chosen[best > 0]
                if not len(ids):
                    continue
                # First-order sensitivity of y dot GLU(sqrt(d) * x) to
                # the value row, gate row and matching output column.
                v, g, out = a[ids], gate[ids], c[ids]
                dv = math.sqrt(d) * g * out
                factors = torch.stack((dv, dv * v * (1-g), v * g), 1).cpu().double()
                step = factors[:, :, None] * torch.stack((x, x, y))
                step *= (gain * math.sqrt(d) / depth) / step.square().sum().clamp_min(1e-12)
                step *= max_change / step.abs().max().clamp_min(max_change)
                shifts.append(step)
                indices.extend((layer, start + i//h, i%h) for i in ids.tolist())
    ids = torch.tensor(indices, dtype=torch.long).reshape(-1, 3)
    if not shifts:
        empty = torch.empty(0, 3, d, dtype=model.tokens.weight.dtype)
        return WidePatch(layout, ids, empty, empty.clone(), max_change)
    prior = torch.stack(tuple(_rows(model, ids, d, h))).view(-1, 3, d).cpu()
    if not prior.isfinite().all():
        raise ValueError("Nonfinite GLU source")
    after = (prior.double() + torch.cat(shifts)).to(prior.dtype)
    # Round inward if the nearest representable change exceeds the hard bound.
    outside = (after.double() - prior.double()).abs() > max_change
    after[outside] = torch.nextafter(after[outside], prior[outside])
    keep = (after != prior).flatten(1).any(1)
    return WidePatch(layout, ids[keep], prior[keep], after[keep], max_change)
