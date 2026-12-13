"""Fresh, balanced 12-sensor worlds for comparing transplanted writers.

Only x and y are visible during a lesson. A probe supplies q alone. The
grader owns truth (signed changes), active (affected sensors) and families.
Novel means excluded from this practice schedule, not all prior training.
"""
from dataclasses import dataclass

import torch

from .circuit_panels import unpack


PRACTICE = ("switch", "parity")
NOVEL = ("majority", "selector", "gated_parity")


@dataclass(frozen=True)
class Panel:
    x: torch.Tensor
    y: torch.Tensor
    q: torch.Tensor
    truth: torch.Tensor
    active: torch.Tensor
    families: tuple[str, ...]


def _law(family, a, b, c):
    """Three effects in parallel, each with its own signed input triple."""
    if family == "switch":
        return a
    if family == "parity":
        return a*b
    if family == "majority":
        return (a+b+c).sign()
    if family == "selector":
        return torch.where(c > 0, a, b)
    if family == "gated_parity":
        return torch.where(c > 0, a*b, a)
    raise ValueError("Unknown world family")


def panel(seed: int, n: int, *, exam: bool) -> Panel:
    """Draw n worlds per family, novel families first on the exam.

    Sample support uniformly before balancing the probes. Four probes per
    three-bit effect pattern make the no-learning rate 1/8 even if a system
    knows the three output locations. Shuffle probes to conceal the strata.
    """
    if type(seed) is not int or type(n) is not int or n < 1 or type(exam) is not bool:
        raise ValueError("Expected integer seed, positive worlds per family and bool exam")
    kinds = NOVEL + PRACTICE if exam else PRACTICE
    families = tuple(name for name in kinds for _ in range(n))
    with torch.device("cpu"):
        rng = torch.Generator().manual_seed(seed)
        # Use the same input partition as the hybrid writer's original study.
        partition = torch.Generator().manual_seed(325979)
        pool = unpack(torch.randperm(4096,generator=partition).chunk(2)[int(exam)])
        powers = torch.tensor([1,2,4])
        rows = []
        for family in families:
            positions = torch.randperm(12,generator=rng)
            inputs, active = positions.split((9,3))
            signs = torch.randint(2,(9,),generator=rng).float()*2-1
            states = pool[torch.randperm(len(pool),generator=rng)]
            operands = (states[:,inputs]*signs).chunk(3,-1)
            changes = _law(family,*operands)
            # Take the first four hits per stratum in the already random
            # order, excluding all 16 visible states. No replacement.
            codes = ((changes[16:]>0).long()*powers).sum(-1)
            groups = [torch.where(codes==k)[0][:4] for k in range(8)]
            if any(len(g)!=4 for g in groups):
                raise RuntimeError("Insufficient states for a balanced probe set")
            probes = torch.cat(groups)[torch.randperm(32,generator=rng)]+16
            ids = torch.cat([torch.arange(16),probes])
            x,q = states[ids].split((16,32))
            effect = -torch.ones_like(states[ids])
            effect[:,active] = changes[ids]
            rows.append((x,-x*effect[:16],q,effect[16:],active))
        return Panel(*(torch.stack(v) for v in zip(*rows,strict=True)),families)
