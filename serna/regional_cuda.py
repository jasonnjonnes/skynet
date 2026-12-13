"""CUDA kernels for the 256-wide regional groups on Ampere and newer GPUs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate(X, Up, Down, Grad, Z, Counts,
          T, D: tl.constexpr, H: tl.constexpr, BACK: tl.constexpr,
          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    group = tl.program_id(2)
    start = tl.program_id(1) * M
    count = tl.load(Counts + group)
    if start >= count:
        return
    i = start + tl.arange(0, M)
    j = tl.program_id(0) * N + tl.arange(0, N)
    a = tl.full((M, N), 0, tl.float32)
    b = tl.full((M, N), 0, tl.float32)
    dg = tl.full((M, N), 0, tl.float32)
    for k in range(0, D, K):
        l = k + tl.arange(0, K)
        xi = (group * T + i[:, None]) * D + l[None, :]
        wi = (group * (2 * H) + j[None, :]) * D + l[:, None]
        x = tl.load(X + xi, i[:, None] < count, other=0.)
        a = tl.dot(x, tl.load(Up + wi), a)
        b = tl.dot(x, tl.load(Up + wi + H * D), b)
        if BACK:
            grad = tl.load(Grad + xi, i[:, None] < count, other=0.)
            w = tl.load(Down + (group * D + l[:, None]) * H + j[None, :])
            dg = tl.dot(grad, w, dg)
    a = a.to(tl.bfloat16).to(tl.float32)
    s = tl.sigmoid(b.to(tl.bfloat16).to(tl.float32))
    if BACK:
        dg = dg.to(tl.bfloat16).to(tl.float32)
        dz = dg * s
        at = (group * T + i[:, None]) * (H * 2) + j[None, :]
        tl.store(Z + at, dz, i[:, None] < count)
        tl.store(Z + at + H, dz * (1. - s) * a, i[:, None] < count)
    else:
        at = (group * T + i[:, None]) * H + j[None, :]
        tl.store(Z + at, a * s, i[:, None] < count)


@triton.jit
def _linear(Z, W, Y, Counts, T, D: tl.constexpr, L: tl.constexpr,
            BACK: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    group = tl.program_id(2)
    start = tl.program_id(1) * M
    count = tl.load(Counts + group)
    if start >= count:
        return
    i = start + tl.arange(0, M)
    j = tl.program_id(0) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0, tl.float32)
    for k in range(0, L, K):
        l = k + tl.arange(0, K)
        # X has a padded stride rounded to a whole tile.
        z = tl.load(Z + (group * T + i[:, None]) * L + l[None, :])
        if BACK:
            w = tl.load(W + (group * L + l[:, None]) * D + j[None, :])
        else:
            w = tl.load(W + (group * D + j[None, :]) * L + l[:, None])
        acc = tl.dot(z, w, acc)
    tl.store(Y + (group * T + i[:, None]) * D + j[None, :], acc, i[:, None] < count)


def project(x, up, down, counts, grad=None, gate_tiles=(64, 64, 64), out_tiles=(64, 64, 64)):
    units, t, d = x.shape
    h = down.size(2)
    back = grad is not None
    length = h * (2 if back else 1)
    z = x.new_empty(units, t, length)
    y = torch.empty_like(x)
    m, n, k = gate_tiles
    _gate[(h // n, triton.cdiv(t, m), units)](
        x, up, down, grad, z, counts, t, d, h, back, m, n, k, num_warps=4, num_stages=2)
    m, n, k = out_tiles
    _linear[(d // n, triton.cdiv(t, m), units)](
        z, up if back else down, y, counts, t, d, length, back, m, n, k, num_warps=4, num_stages=3)
    return y, z


@triton.jit
def _rank(A, Rank, Counts, B, U: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    p = tl.arange(0, BLOCK)
    active = tl.load(A + p * U + g, p < B, other=0.) > 0
    rank = tl.cumsum(active.to(tl.int32), axis=0) - 1
    tl.store(Rank + p * U + g, tl.where(active, rank, -1), p < B)
    tl.store(Counts + g, tl.sum(active.to(tl.int32), axis=0))


@triton.jit
def _gather(X, Rank, A, Rows, Raw, DA, B, T, U: tl.constexpr, G: tl.constexpr,
            D: tl.constexpr, BACK: tl.constexpr, M: tl.constexpr):
    g = tl.program_id(1)
    p = tl.program_id(0) * M + tl.arange(0, M)
    rank = tl.load(Rank + p * U + g, p < B, other=-1)
    active = rank >= 0
    j = tl.arange(0, D)
    at = (g * T + rank[:, None]) * D + j[None, :]
    src = (p[:, None] * (U // G) + g // G) * D + j[None, :]
    x = tl.load(X + src, active[:, None], other=0.).to(tl.float32)
    if BACK:
        y = tl.load(Raw + at, active[:, None], other=0.).to(tl.float32)
        w = tl.load(A + p * U + g, active, other=0.)
        tl.store(DA + p * U + g, tl.sum(x * y, axis=1), p < B)
        x = x * w[:, None]
    tl.store(Rows + at, x, active[:, None])


@triton.jit
def _merge(Rows, Rank, A, Y, T, U: tl.constexpr, G: tl.constexpr,
           D: tl.constexpr, WEIGHTED: tl.constexpr):
    row = tl.program_id(0)
    groups = tl.arange(0, G)
    rank = tl.load(Rank + row * G + groups)
    unit = (row % (U // G)) * G + groups
    offsets = (unit * T + rank)[:, None] * D + tl.arange(0, D)[None, :]
    vals = tl.load(Rows + offsets, rank[:, None] >= 0, other=0.).to(tl.float32)
    if WEIGHTED:
        vals = vals * tl.load(A + row * G + groups)[:, None]
    tl.store(Y + row * D + tl.arange(0, D), tl.sum(vals, axis=0))


class ParallelGLU(torch.autograd.Function):
    """One grid spans every region. GPU-local row counts skip inactive tiles."""

    @staticmethod
    def forward(ctx, x, activity, up, down, indices, *trainable):
        b, t, regions, d = x.shape
        n = b * t
        stride = triton.cdiv(n, 64) * 64
        units = up.size(0)
        groups = activity.size(-1)
        rank = torch.empty_like(activity, dtype=torch.int32)
        counts = rank.new_empty(units)
        rows = up.new_empty(units, stride, d)
        _rank[(units,)](activity, rank, counts, n, units, triton.next_power_of_2(n))
        _gather[(triton.cdiv(n, 16), units)](x, rank, activity, rows, None, None,
                                               n, stride, units, groups, d, False, 16)
        raw, z = project(rows, up, down, counts)
        del z
        out = torch.empty_like(x)
        _merge[(n * regions,)](raw, rank, activity, out, stride, units, groups, d, True)
        ctx.save_for_backward(rows, activity, up, down, raw, rank, counts)
        ctx.indices = indices
        ctx.dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad):
        rows, activity, up, down, raw, rank, counts = ctx.saved_tensors
        b, t, regions, groups = activity.shape
        n = b * t
        units, stride, d = rows.shape
        grad = grad.contiguous()
        dact = torch.empty_like(activity)
        go = torch.empty_like(rows)
        _gather[(triton.cdiv(n, 16), units)](grad, rank, activity, go, raw, dact,
                                               n, stride, units, groups, d, True, 16)
        dx, dz = project(rows, up, down, counts, go)
        result = grad.new_empty((b, t, regions, d), dtype=ctx.dtype)
        _merge[(n * regions,)](dx, rank, activity, result, stride, units, groups, d, False)
        # Only plastic groups require matrix gradients. Mask unused row storage
        # before the contractions, including entirely silent groups.
        grads = []
        if ctx.indices:
            with torch.autocast(device_type="cuda", enabled=False):
                positions = torch.arange(stride, device=rows.device)[:, None]
                for i in ctx.indices:
                    live = positions < counts[i]
                    x = rows[i].masked_fill(~live, 0)
                    y = go[i].masked_fill(~live, 0)
                    z = dz[i].masked_fill(~live, 0)
                    h = torch.nn.functional.glu(x @ up[i].T)
                    grads.extend((z.T @ x, y.T @ h))
        return result, dact, None, None, None, *grads


@triton.jit
def _scan_kernel(Input, Decay, Previous, Result, Length, RowStride, BatchStride,
                 WIDTH: tl.constexpr, SIZE: tl.constexpr):
    # Each channel is a separate recurrence. Keep its carry in a register.
    batch = tl.program_id(1)
    d = tl.program_id(0) * SIZE + tl.arange(0, SIZE)
    keep = tl.load(Decay + d)
    state = tl.load(Previous + batch * WIDTH + d).to(tl.float32)
    for step in range(Length):
        x = tl.load(Input + batch * BatchStride + step * RowStride + d).to(tl.float32)
        state = (1.0 - keep) * x + keep * state
        tl.store(Result + (batch * Length + step) * WIDTH + d, state)


@triton.jit
def _scan_grad(Input, Decay, Previous, Result, Gradient, DX, DD, DP,
               Length, RowStride, BatchStride, DYRow, DYBatch, DYChannel,
               WIDTH: tl.constexpr, SIZE: tl.constexpr):
    batch = tl.program_id(1)
    d = tl.program_id(0) * SIZE + tl.arange(0, SIZE)
    keep = tl.load(Decay + d)
    prior = tl.load(Previous + batch * WIDTH + d).to(tl.float32)
    adjoint = tl.full((SIZE,), 0., tl.float32)
    change = tl.full((SIZE,), 0., tl.float32)
    for t in range(Length):
        step = Length - t - 1
        x = tl.load(Input + batch * BatchStride + step * RowStride + d).to(tl.float32)
        offset = (batch * Length + step) * WIDTH + d
        y0 = tl.load(Result + offset - WIDTH, mask=step > 0, other=0.)
        before = tl.where(step > 0, y0, prior)
        incoming = tl.load(Gradient + batch * DYBatch + step * DYRow + d * DYChannel)
        adjoint = adjoint + incoming.to(tl.float32)
        tl.store(DX + offset, adjoint * (1.0 - keep))
        change += adjoint * (before - x)
        adjoint *= keep
    tl.store(DD + batch * WIDTH + d, change)
    tl.store(DP + batch * WIDTH + d, adjoint)


class ChannelScan(torch.autograd.Function):
    """FP32 recurrence and reverse-mode derivative with no prefix buffers."""

    @staticmethod
    def forward(ctx, x, decay, previous):
        b, t, d = x.shape
        out = x.new_empty(b, t, d, dtype=torch.float32)
        _scan_kernel[(d // 64, b)](x, decay, previous, out, t, x.stride(1), x.stride(0),
                                    d, 64, num_warps=2)
        ctx.save_for_backward(x, decay, previous, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, decay, previous, out = ctx.saved_tensors
        b, t, d = x.shape
        dx = x.new_empty(b, t, d)
        dd = decay.new_empty(b, d)
        dp = torch.empty_like(previous)
        _scan_grad[(d // 64, b)](x, decay, previous, out, grad, dx, dd, dp, t,
                                  x.stride(1), x.stride(0), grad.stride(1),
                                  grad.stride(0), grad.stride(2), d, 64, num_warps=2)
        return dx, dd.sum(0), dp
