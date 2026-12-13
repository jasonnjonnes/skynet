"""Regional GLUs with selective weight gradients and activation recomputation."""

import torch
from torch.nn import functional as F


def _project(rows, bank, spans, transpose=False):
    if transpose:
        bank = bank.transpose(1, 2)
    if spans is None:
        return torch.bmm(rows, bank)
    # Each nonempty group writes directly into its slice. No copies of
    # the 300 MiB weight bank or per-group concatenation.
    result = rows.new_empty(rows.size(0), bank.size(2))
    sizes = [s.stop - s.start for s in spans.values()]
    matrices = bank.unbind()
    for i, x, y in zip(spans, rows.split(sizes), result.split(sizes)):
        torch.mm(x, matrices[i], out=y)
    return result


class _GroupedGLU(torch.autograd.Function):
    # The packed bank shares storage with the individual parameters. Autograd
    # receives only the trainable views, never a gradient for the entire bank.
    @staticmethod
    def forward(ctx, rows, up, down, spans, indices, *trainable):
        ctx.save_for_backward(rows, up, down)
        ctx.indices = indices
        ctx.spans = spans
        z = _project(rows, up, spans, transpose=True)
        return _project(F.glu(z), down, spans, transpose=True)

    @staticmethod
    def backward(ctx, grad):
        rows, up, down = ctx.saved_tensors
        spans = ctx.spans
        with torch.autocast(device_type=rows.device.type, enabled=False):
            z = _project(rows, up, spans, transpose=True)
            dz = torch.ops.aten.glu_backward(_project(grad, down, spans), z, -1)
            weights = []
            for i in ctx.indices:
                if spans is not None and i not in spans:
                    # Adam must see the same zero gradient as in a padded batch.
                    weights.extend((torch.zeros_like(up[i]), torch.zeros_like(down[i])))
                else:
                    section = i if spans is None else spans[i]
                    weights.extend((dz[section].T @ rows[section], grad[section].T @ F.glu(z[section])))
            dx = _project(dz, up, spans) if ctx.needs_input_grad[0] else None
        return dx, None, None, None, None, *weights


@torch.no_grad()
def pack(block):
    """Pack once, keeping checkpoint keys and optimizer parameter identities."""
    for layer, name in ((0, 'bank_in'), (2, 'bank_out')):
        matrix = torch.stack([unit[layer].weight for unit in block.skills])
        for unit, view in zip(block.skills, matrix.unbind()):
            unit[layer].weight.data = view
        block.register_buffer(name, matrix, persistent=False)
    block.batched = True
    block.parallel_glu = parallel_kernel(block)


def parallel_kernel(block):
    """Use the fused implementation only on the tested bank layout and platform."""
    up, down = block.bank_in, block.bank_out
    if (not up.is_cuda or up.dtype != torch.bfloat16 or down.dtype != up.dtype
            or up.shape != (48, 8704, 256) or down.shape != (48, 256, 4352)
            or not up.is_contiguous() or not down.is_contiguous()
            or torch.version.hip or torch.cuda.get_device_capability(up.device) != (8, 6)):
        return None
    try:
        import triton
        if int(triton.__version__.split(".")[0]) < 3:
            return None
        from .regional_cuda import ParallelGLU
    except ImportError:
        return None
    return ParallelGLU


def use_compact(counts, capacity):
    # On the 3060 the launch overhead outweighs the saved work on short rows.
    return capacity >= 96 and sum(counts) < 0.65 * len(counts) * capacity


def grouped_signal(block, x, activity):
    # During whole-core practice, accumulate the small input/output factors
    # and form each bank gradient once, after backprop through every use.
    collect = getattr(block, "collect_glu", None)
    if collect is not None and torch.is_grad_enabled():
        result = _signal(block, x, activity, ())
        if result.requires_grad:
            result.register_hook(lambda grad: collect(x.detach(), activity.detach(), grad.detach()))
        return result
    return _signal(block, x, activity, block.plastic_indices)


def _signal(block, x, activity, indices):
    b, t, regions, width = x.shape
    groups = activity.size(-1)
    units = regions * groups
    up, down = block.bank_in, block.bank_out
    if (block.parallel_glu is not None and b * t <= 512 and width == 256
            and regions == 6 and groups == 8 and activity.dtype == torch.float32
            and x.device == up.device and x.dtype in (torch.float32, torch.bfloat16)):
        params = [block.skills[i][j].weight for i in indices for j in (0, 2)]
        return block.parallel_glu.apply(x.contiguous(), activity.contiguous(), up, down, indices, *params)
    weights = activity.reshape(b * t, units).T
    active = weights > 0
    counts = active.sum(1).tolist()
    capacity = max(counts)
    if not capacity:
        return torch.zeros_like(x)
    spans = None
    if use_compact(counts, capacity):
        # Nonzero returns lexicographic (group, token) order, hence a single
        # contiguous slice per active group. Keep the same local firing mask.
        spans = {}
        offset = 0
        for i, size in enumerate(counts):
            if size:
                spans[i] = slice(offset, offset + size)
                offset += size
        unit, row = active.nonzero(as_tuple=True)
    else:
        # For short or dense inputs one batched GEMM beats many small launches.
        row = active.int().argsort(dim=1, descending=True, stable=True)[:, :capacity]
        unit = torch.arange(units, device=x.device)[:, None]
    source = row * regions + unit // groups
    dest = source * groups + unit % groups
    gathered = x.reshape(-1, width).index_select(0, source.flatten())
    gathered = gathered.view(*source.shape, width).to(up.dtype)
    params = [block.skills[i][j].weight for i in indices for j in (0, 2)]
    with torch.autocast(device_type=x.device.type, enabled=False):
        out = _GroupedGLU.apply(gathered, up, down, spans, indices, *params)
        out = out * activity.reshape(-1).index_select(0, dest.flatten()).view(*source.shape, 1).to(x.dtype)
    # Each destination is unique. Fixed reduction order avoids atomic sums.
    buffer = out.new_zeros(b * t * units, width)
    buffer.index_copy_(0, dest.flatten(), out.reshape(-1, width))
    return buffer.view(b, t, regions, groups, width).sum(-2).to(x.dtype)
