"""Non-neural controls fitted solely on the visible transition history."""
from itertools import combinations

import torch

from .circuit_baselines import BITS, fit
from .subconscious import effect


def _decide(votes):
    # A tie, including an unseen cell with no votes, preserves the bit.
    return torch.where(votes > 0, 1., -1.).float()


def _tables(x, observed, q):
    """Fit truth tables of up to two and up to three inputs per output.

    Sum of absolute signed cell counts equals twice the number fitted correctly
    minus the history length. Prefer the smallest tables on equal accuracy.
    Within that size let all best tables vote equally, with empty cells abstaining.
    """
    def cells(rows, inputs):
        cell = rows[...,inputs[0]]
        for column in inputs[1:]:
            cell = 2*cell + rows[...,column]
        return cell.mT[...,None].expand(-1,-1,-1,BITS)

    x,q = (rows.gt(0).long() for rows in (x,q))
    votes = observed.sum(1,keepdim=True)  # constant predictor
    best = votes.abs()
    results = {}
    for size in (1,2,3):
        if (best < x.size(1)).any():
            inputs = torch.tensor(list(combinations(range(BITS),size)),device=x.device).mT
            n = inputs.size(1)
            counts = observed.new_zeros(len(x),n,1 << size,BITS)
            counts.scatter_add_(2,cells(x,inputs),observed[:,None].expand(-1,n,-1,-1))
            score = counts.abs().sum(2)
            top = score.amax(1,keepdim=True)
            decisions = counts.sign() * (score == top)[:,:,None,:]
            proposal = decisions.gather(2,cells(q,inputs)).sum(1)
            votes = torch.where(top > best,proposal,votes)
            best = torch.maximum(best,top)
        if size >= 2:
            results["local" if size == 2 else "triple"] = _decide(votes.expand_as(q))
    return results


@torch.no_grad()
def predictions(x, y, q):
    """CPU [batch, observations, 12] before/after states and fresh query states.

    Each returned [batch, queries, 12] tensor contains +1 for a predicted change
    or -1 for persistence. Each row of the batch is an independent history.
    """
    if (any(t.device.type != "cpu" or t.ndim != 3 or t.size(-1) != BITS
            or t.dtype in (torch.bool,torch.uint8) or t.is_complex() for t in (x,y,q))
            or x.shape != y.shape or len(x) != len(q) or not len(x) or not q.size(1)
            or any(not ((t == 1) | (t == -1)).all() for t in (x,y,q))):
        raise ValueError("Expected matching signed CPU sensor rows of width 12")
    x,y,q = x.float(),y.float(),q.float()
    if not x.size(1):
        return {key: -torch.ones_like(q) for key in ("lookup","majority","nearest","local","triple")}
    observed = effect(x,y)
    return dict(lookup=effect(q,fit("lookup",x,y)(q)),
                majority=_decide(observed.sum(1,keepdim=True)).expand_as(q).clone(),
                nearest=effect(q,fit("nearest",x,y)(q)),
                **_tables(x,observed,q))
