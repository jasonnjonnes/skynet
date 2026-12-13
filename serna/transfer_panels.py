"""Paired synthetic worlds for testing transfer under a change of sensor roles.

Only the public input and observed output pairs are available to the learner.
The query answers, target output indices, families and conditions are grading
information. All controls use the same input budget and identical target task.
"""
from dataclasses import dataclass

import torch


CONDITIONS = ("remapped", "identical", "partial", "misleading", "unrelated")
FAMILIES = ("switch", "parity", "conjunction", "disjunction", "implication")


@dataclass(frozen=True)
class Panel:
    source_x: torch.Tensor
    source_y: torch.Tensor
    target_x: torch.Tensor
    target_y: torch.Tensor
    queries: torch.Tensor
    truth: torch.Tensor
    original_truth: torch.Tensor
    active: torch.Tensor
    unrelated_y: torch.Tensor
    shuffled_y: torch.Tensor
    conditions: tuple[str, ...]
    families: tuple[str, ...]


def _cycle(n, width, rng):
    """Random one-cycle permutation. Every role moves to a different slot."""
    order = torch.rand(n, width, generator=rng).argsort(1)
    return torch.empty_like(order).scatter_(1, order, order.roll(1, 1))


def _law(x, roles, family, sign):
    """Compute signed toggle effects, with −1 meaning that the bit persists."""
    def column(indices):
        return indices[:, None].expand(-1, x.size(1), -1)

    u, v, output = roles.chunk(3, 1)
    a = x.gather(2, column(u))
    b = x.gather(2, column(v))
    polarity = sign[:, None, None]
    # Reuse one operator across the three rows. Keep truth tables distinct
    # under input permutations, including for the unrelated source control.
    candidates = (polarity*a, polarity*a*b, torch.minimum(a, b),
                  torch.maximum(a, b), torch.maximum(-a, b))
    changes = torch.stack(candidates, -1).gather(-1, column(family)[..., None])
    return torch.full_like(x, -1.).scatter_(2, column(output), changes.squeeze(-1))


def panel(seed, n, *, exam, bits=12, exclude=None):
    """Draw n target worlds and pair each with five kinds of source experience.

    Rows are condition-major. The i-th row of every condition shares source
    inputs, target data and probes. Only the source law changes. Remapped and
    identical use the target law on new or unchanged roles. Partial reuses two
    of the three rules on new roles. Misleading and unrelated change all three
    rules on unchanged or new roles. The unrelated_y control changes all three
    rules while preserving each row's source wiring. The shuffled_y control
    keeps the joint distribution of source effects but breaks input alignment.

    All *_y fields hold observed sensor states. Both truth fields hold toggle
    effects on queries, matching the world learner's signed predictions.
    """
    if (type(seed) is not int or type(n) is not int or n < 1 or type(exam) is not bool
            or type(bits) is not int or not 7 <= bits <= 16):
        raise ValueError("Expected integer seed, positive target count, bool exam and 7–16 sensors")
    with torch.device("cpu"):
        rng = torch.Generator().manual_seed((seed + int(exam)*1000000007) % (1 << 63))
        # Match the metaplastic study's practice/exam partition at 12 bits.
        # Even the tiny 7-bit model has 64 distinct states in each half.
        pool = torch.randperm(1 << bits, generator=torch.Generator().manual_seed(325979))
        pool = pool.chunk(2)[int(exam)]
        if exclude is not None:
            # A live lesson must be disjoint from the actual parent archive.
            # Sample without replacement from the remaining pool, independent
            # of the held-out answers and of the randomly selected operator.
            if exclude.ndim!=2 or exclude.size(1)!=bits or not (exclude.abs()==1).all():
                raise ValueError("Expected signed historical input rows")
            used = ((exclude.cpu()>0).long()<<torch.arange(bits)).sum(-1)
            pool = pool[~torch.isin(pool,used)]
            if len(pool)<64:
                raise ValueError("Insufficient unused states for an independent lesson")
        indices = torch.rand(n, len(pool), generator=rng).argsort(1)[:, :64]
        states = ((pool[indices, None] >> torch.arange(bits)) & 1).float()*2-1
        source, target, probes = states.split((24, 16, 24), 1)

        # Three independent operand pairs plus three destinations on the full
        # model. Tiny models share some operands but never a destination.
        positions = torch.rand(n, bits, generator=rng).argsort(1)
        inputs = positions[:, torch.arange(6) % (bits-3)]
        active = positions[:, -3:]
        roles = torch.cat((inputs, active), 1)
        moved = _cycle(n, bits, rng).gather(1, roles)

        # Every complete block of five worlds contains one of each operator.
        k = len(FAMILIES)
        family = torch.cat([torch.randperm(k, generator=rng) for _ in range((n+k-1)//k)])[:n]
        same = family[:, None].expand(-1, 3)
        other = (same + torch.randint(1, k, (n, 1), generator=rng)) % k
        changed = torch.randint(3, (n, 1), generator=rng)
        partial = same.scatter(1, changed, other[:, :1])
        sign = torch.randint(2, (n,), generator=rng).float()*2-1

        def repeat(t):
            return t.repeat(len(CONDITIONS), *([1]*(t.ndim-1)))

        # Keep the mapping and operator parameters private to this generator.
        layout = torch.cat((moved, roles, moved, roles, moved))
        operations = torch.cat((same, same, partial, other, other))
        x = repeat(source)
        old = _law(torch.cat((x, repeat(probes)), 1), layout, operations, repeat(sign))
        effects, original = old.chunk(2, 1)
        unrelated = _law(x, layout, repeat(other), repeat(sign))
        order = repeat(_cycle(n, 24, rng))
        shuffled = effects.gather(1, order[..., None].expand_as(effects))
        observed = _law(torch.cat((target, probes), 1), roles, same, sign)
        return Panel(
            source_x=x, source_y=-x*effects, target_x=repeat(target),
            target_y=repeat(-target*observed[:, :16]), queries=repeat(probes),
            truth=repeat(observed[:, 16:]), original_truth=original.clone(),
            active=repeat(active), unrelated_y=-x*unrelated, shuffled_y=-x*shuffled,
            conditions=tuple(c for c in CONDITIONS for _ in range(n)),
            families=tuple(FAMILIES[i] for i in family.tolist()) * len(CONDITIONS))
