"""Propose reversible core edits in whole connections between disjoint neuron groups."""
import torch

from .core_consolidation import ALLOWED_REGIONS, MAX_CHANGE, CorePatch, _bound, _projection, _sparse_values
from .custom import REGIONS


def _members(basis, width, rank):
    values = basis.detach().cpu()
    mask = values.ne(0)
    if (values.shape != (width, rank) or not values.isfinite().all()
            or not (mask.sum(1) == 1).all() or not mask.any(0).all()):
        raise ValueError("Expected disjoint, nonempty groups covering every neuron")
    return [torch.where(column)[0] for column in mask.T]


@torch.no_grad()
def propose_groups(system, memory, regions, *, blocks_per_region=2, max_change=MAX_CHANGE):
    """Rank by absolute slow coefficient, then keep every representable change in each block.

    Ties follow output-major matrix order. A selected block whose changes all
    round away still consumes its place in the budget.
    """
    _bound(max_change)
    names = (regions,) if isinstance(regions, str) else tuple(regions)
    if not names or any(r not in ALLOWED_REGIONS for r in names) or len(set(names)) != len(names):
        raise ValueError("Choose distinct, writable regions")
    if type(blocks_per_region) is not int or blocks_per_region < 1:
        raise ValueError("Expected a positive block budget per region")
    bridge, layer = system.bridge, system.layer
    weight = _projection(system.model, layer, bridge.width)
    slow = memory.slow
    if (slow.shape != (len(REGIONS), bridge.outputs, bridge.inputs)
            or slow.device != weight.device or not slow.is_floating_point() or not slow.isfinite().all()):
        raise ValueError("Expected one finite consolidated context")

    d = bridge.width // len(REGIONS)
    groups = {}
    for name in names:
        i = REGIONS.index(name)
        groups[i] = (_members(bridge.output_basis[i], d, bridge.outputs),
                     _members(bridge.input_basis[i], d, bridge.inputs))

    # Probe the full live adapter before slicing, preserving its norm cap
    # and scale even when most of a region's coefficients are not selected.
    with torch.autocast(device_type=weight.device.type, enabled=False):
        adapter, scale = system.edits(memory.reset_to_slow())[layer]
        eye = torch.eye(d, device=weight.device, dtype=torch.float32).repeat(1, len(REGIONS))
        residual = (adapter(eye[None])[0] * scale[0]).unflatten(1, (len(REGIONS), d)).cpu()

    parts = []
    for i, (outputs, inputs) in groups.items():
        start = i * d
        block = weight[start:start+d, start:start+d].cpu()
        coefficients = slow[i].detach().cpu().flatten().abs()
        order = coefficients.argsort(descending=True, stable=True)[:blocks_per_region]
        for index in order.tolist():
            out_group, in_group = divmod(index, bridge.inputs)
            rows, cols = outputs[out_group], inputs[in_group]
            old = block[rows[:, None], cols]
            delta = residual[:, i, :].T[rows[:, None], cols]
            # Reuse the core's clipping and dtype rounding rules, with no
            # individual-weight quota inside the selected Cartesian product.
            ids, before, after = _sparse_values(old, delta, old.numel(), max_change)
            parts.append((start + rows[ids // len(cols)], start + cols[ids % len(cols)], before, after))
    return CorePatch(layer, bridge.width, *(torch.cat(group) for group in zip(*parts)), max_change)
