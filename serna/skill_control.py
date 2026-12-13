"""A history-matched table control for whole-button recall and row reuse.

Study and test supply signed states only. Each local_table fit uses a
two-input structural prior, without the actual dependencies or button IDs.
The history contains the inferred Boolean functions, never exam outcomes.
"""
from dataclasses import dataclass

import torch

from .circuit_baselines import predict
from .circuit_exam import local_table
from .circuit_panels import pack, unpack
from .circuit_world import BITS
from .subconscious import features


CHUNK = 32


def _states(value):
    if (value.ndim != 3 or not value.numel() or value.size(-1) != BITS
            or not value.is_floating_point()):
        raise ValueError("Expected floating [buttons, observations, 12] states")
    cpu = value.detach().cpu()
    if not (cpu.abs() == 1).all():
        raise ValueError("Expected signed states")
    return cpu.float()


def _observations(x, y):
    if x.shape != y.shape:
        raise ValueError("One outcome is needed for each observed input")
    return _states(x), _states(y)


@dataclass(frozen=True)
class TableHistory:
    # [4096, functions] effect bits, [laws, 12] function IDs, [functions]
    # portable eligibility. All tensors are on CPU.
    effects: torch.Tensor
    laws: torch.Tensor
    portable: torch.Tensor

    def _candidates(self, x, y):
        target = x != y
        seen = self.effects[pack(x)]
        # First require every observation of a candidate output to agree.
        agrees = (seen[:, :, None, :] == target[..., None]).all(1)
        # Check whether all twelve outputs jointly identify a stored law.
        full = agrees[:, torch.arange(BITS), self.laws].all(-1)
        supported = torch.zeros_like(agrees, dtype=torch.int32)
        supported.scatter_add_(2, self.laws.T.expand(len(x), -1, -1),
                               full[:, None, :].expand(-1, BITS, -1).int())
        variable = target.any(1) & ~target.all(1)
        transferable = agrees & variable[..., None] & self.portable
        return torch.where(full.any(1)[:, None, None], supported > 0, transferable)

    @torch.no_grad()
    def __call__(self, x8, y8, q):
        """Use whole laws first, otherwise compose supported rows.

        On each query, use only unanimous candidate votes at each output.
        Where support gives no match or compatible functions disagree, retain
        the local table fitted on the current support alone.
        """
        x, y = _observations(x8, y8)
        query = _states(q)
        if len(query) != len(x):
            raise ValueError("Expected one query set per observed button")
        result = []
        for a,b,questions in zip(x.split(CHUNK), y.split(CHUNK), query.split(CHUNK), strict=True):
            selected = self._candidates(a,b)
            count = selected.sum(-1)[:, None]
            local = predict(local_table(a,b), questions)
            # Matrix multiplication avoids a [batch, queries, 12, history]
            # intermediate. Accumulate each distinct Boolean function once.
            votes = self.effects[pack(questions)].float() @ selected.float().mT
            unanimous = (count > 0) & ((votes == 0) | (votes == count))
            matched = torch.where(votes > 0, -questions, questions)
            result.append(torch.where(unanimous, matched, local))
        return torch.cat(result).to(q)


@torch.no_grad()
def fit_history(x, y):
    """Infer a whole rule per study button and keep variable component rows."""
    x, y = _observations(x, y)
    matrices = torch.cat([local_table(a,b) for a,b in zip(x.split(CHUNK), y.split(CHUNK), strict=True)])
    rows, index = torch.unique(matrices.flatten(0,1), dim=0, return_inverse=True)
    # Enumerate the public input alphabet using the *inferred* rule only.
    # Different fits can represent the same function, especially when a
    # local table cell was unobserved. Deduplicate again on exact outputs.
    basis = features(unpack(torch.arange(1 << BITS)))
    flips = (basis @ rows.T > 0).T.contiguous()
    unique, canonical = torch.unique(flips, dim=0, return_inverse=True)
    laws = canonical[index].view(-1, BITS)
    variable = (x != y).any(1) & (x == y).any(1)
    portable = torch.zeros(len(unique), dtype=torch.bool)
    portable[laws[variable]] = True
    return TableHistory(unique.T.contiguous(), torch.unique(laws, dim=0), portable)
