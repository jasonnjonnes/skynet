"""Tiny hidden-action lessons with disjoint observation and query states."""

import torch


def _apply_law(states, rng, previous=None):
    batch, length, bits = states.shape
    options = dict(device=states.device, generator=rng)

    # A permutation of ranks chooses a nonempty minority of output bits.
    count = torch.randint(1, (bits - 1) // 2 + 1, (batch, 1), **options)
    active = torch.rand(batch, bits, **options).argsort(-1) < count
    if previous is not None:
        # A drift event must change the law even when the same outputs were drawn.
        same = (active == previous).all(-1, keepdim=True)
        active = torch.where(same, active.roll(1, -1), active)

    # Draw two distinct inputs per output, excluding that output itself.
    scores = torch.rand(batch, bits, bits, **options) - torch.eye(bits, device=states.device)
    inputs = scores.topk(2, dim=-1).indices.flatten(1)
    gathered = states.gather(2, inputs[:, None].expand(-1, length, -1))
    first, second = gathered[..., ::2], gathered[..., 1::2]

    # The five equally likely active multipliers are -1, +a, -a, +ab and -ab.
    # A negative multiplier flips the bit, a positive one leaves it unchanged.
    kind = torch.randint(5, (batch, 1, bits), **options)
    value = torch.where(kind >= 3, first * second, first)
    signed = torch.where(kind % 2 == 0, -value, value)
    effect = torch.where(kind == 0, -1., signed)
    return states * torch.where(active[:, None], effect, 1.), active


def lesson(seed: int, batch: int = 16, bits: int = 6, steps: int = 16, probes: int = 8,
           *, device="cpu", drift=False, noise=0.):
    """Sample independent actions in small, exhaustively enumerable binary worlds.

    x and y are observations. query contains held-out inputs. answer and clean
    are evaluator-only next states. Noise independently flips observed output
    bits, and drift replaces the action starting at step steps // 2.
    """
    if not 3 <= bits <= 16:
        raise ValueError("The small-world generator enumerates 3 to 16 bits")
    if batch < 1 or steps < 0 or probes < 1 or steps + probes > (1 << bits):
        raise ValueError("Expected a positive batch and enough states for disjoint observations and queries")
    if not 0 <= noise <= 1:
        raise ValueError("Noise must be a probability")
    rng = torch.Generator(device=device).manual_seed(seed)
    # Draw from opposite ends so changing the support budget preserves queries
    # and earlier observations for the same seed.
    order = torch.rand(batch, 1 << bits, device=device, generator=rng).argsort(-1)
    ids = torch.cat((order[:, :steps], order[:, -probes:]), dim=1)
    shifts = torch.arange(bits, device=device)
    states = ((ids[..., None] >> shifts) & 1).float().mul_(2).sub_(1)
    outputs, active = _apply_law(states, rng)
    if drift:
        cut = steps // 2
        later, _ = _apply_law(states[:, cut:], rng, active)
        outputs[:, cut:] = later
    clean = outputs[:, :steps].contiguous()
    y = clean.clone()
    if noise:
        # Keep corruption matched even when a second law is drawn for drift.
        rng.manual_seed(seed ^ 0x5F23AD)
        corrupt = torch.rand(steps, batch, bits, device=device, generator=rng) < noise
        y = torch.where(corrupt.transpose(0, 1), -y, y)
    return dict(x=states[:, :steps].contiguous(), y=y, query=states[:, steps:].contiguous(),
                answer=outputs[:, steps:].contiguous(), clean=clean)
