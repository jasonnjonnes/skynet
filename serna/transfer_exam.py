"""Read-only, paired transfer exam in the integrated regional learner."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace

import torch

from .subconscious import effect
from .transfer_panels import CONDITIONS, panel


BUDGETS = (1, 2, 4, 8, 16)
MAX_BATCH = 12


@contextmanager
def _isolated(base):
    """Use a private skill bank, including the retrieval cache, for all reads."""
    core, net = base.core, base.net
    bank = net.skills
    modes = [(m,m.training) for owner in (net,core) for m in owner.modules()]
    paths, enabled = core.group_paths, net.transfer.enabled
    try:
        net.eval()
        core.eval()
        net.skills = bank.rebind(bank.space)
        yield
    finally:
        net.skills = bank
        core.group_paths, net.transfer.enabled = paths, enabled
        for module,mode in modes:
            module.training = mode


def _target(net, table, state, x, y, queries):
    predictions = []
    start = 0
    for stop in BUDGETS:
        state,_ = net.observe(state,x[:,start:stop],y[:,start:stop],table)
        predictions.append(net.predict(state,queries,table))
        start = stop
    return torch.stack(predictions,1)


def _trial(base, sx, sy, x, y, queries, cold=False):
    """The learner sees observations and query inputs only.

    The cold branch shares the same source cost and starts a separate blank
    stream. Re-reading the saved source checks isolation across sessions.
    """
    net, table = base.net, base.table
    net.transfer.enabled = True
    # No previously published relation can silently seed a control.
    source = replace(net.empty(len(sx)),binding=None)
    for a,b in zip(sx.split(8,1),sy.split(8,1),strict=True):
        source,_ = net.observe(source,a,b,table)
    prior = net.predict(source,queries,table)
    warm = _target(net,table,net.transfer_from(source),x,y,queries)
    blank = None
    if cold:
        net.transfer.enabled = False
        blank = _target(net,table,net.empty(len(x)),x,y,queries)
        net.transfer.enabled = True
    after = net.predict(source,queries,table)
    if not torch.equal(prior,after):
        raise RuntimeError("Studying the target changed the retained source stream")
    return warm,blank,prior,after


def _lookup(sx, sy, x, y, queries):
    """Exact matches in either experience, with no change on a miss."""
    forecasts = []
    hits = 0
    for stop in BUDGETS:
        observations = torch.cat((sx,x[:,:stop]),1)
        saved = effect(observations,torch.cat((sy,y[:,:stop]),1))
        match = (observations[:,None]==queries[:,:,None]).all(-1)
        seen, index = match.long().max(-1)
        hits += int(seen.sum())
        recalled = saved.gather(1,index[...,None].expand_as(queries))
        forecasts.append(torch.where(seen[...,None].bool(),recalled,-1.))
    return torch.stack(forecasts,1),hits


def _measure(scores, data, n, source=None):
    """The first access to held-out outcomes is here, after predictions."""
    scores = scores.float().cpu()
    if not scores.isfinite().all():
        raise FloatingPointError("Invalid transfer predictions")
    correct = (scores>0)==(data.truth[:n,None]>0)
    exact = correct.all(-1).double().mean(2)
    ids = data.active[:n,None,None].expand(-1,len(BUDGETS),scores.size(2),-1)
    active = correct.gather(-1,ids).double().mean((2,3))
    early = exact[:,:-1].mean(1)
    result = dict(exact=exact.mean(0).tolist(),active=active.mean(0).tolist(),
                  early=float(early.mean()),mean_exact=float(exact.mean()),
                  per_world=early.tolist(),world_exact=exact.tolist(),world_active=active.tolist())
    if source is not None:
        before,after,truth = source
        for name,values in (("source_before",before),("source_after",after)):
            if not values.isfinite().all():
                raise FloatingPointError("Invalid source predictions")
            result[name] = float(((values.cpu()>0)==(truth>0)).all(-1).double().mean())
    return result


def _paired(arms, a, b):
    delta = torch.tensor(arms[a]["world_exact"],dtype=torch.double) - torch.tensor(
        arms[b]["world_exact"],dtype=torch.double)
    # Count correct questions before averaging. Equal totals across different
    # budgets must tie even when fractions of 24 round differently.
    early = (delta[:,:-1]*24).round().mean(1)/24
    return dict(early=float(early.mean()),exact=delta.mean(0).tolist(),
                per_world=early.tolist(),wins=int((early>0).sum()),losses=int((early<0).sum()))


@torch.no_grad()
def examine(base, seed, n=5):
    """Five source conditions share n unique targets and 24 unseen probes each.

    Parent is the same model with both mechanisms disabled. The published
    baseline is reproduced when other model parameters are unchanged.
    """
    base._check()
    net = base.net
    if net.transfer is None:
        raise ValueError("Transfer exam requires a transfer-enabled generation")
    data = panel(seed,n,exam=True,bits=net.bits)

    def run(indices, *, cold=False, paths=True, append_shuffled=False):
        base.core.group_paths = paths
        groups = []
        for select in indices.split(MAX_BATCH):
            sy = data.source_y[select]
            if append_shuffled:
                sy = torch.where((select<n)[:,None,None],data.shuffled_y[select],sy)
            columns = (data.source_x[select],sy,data.target_x[select],
                       data.target_y[select],data.queries[select])
            groups.append(_trial(base,*(c.to(base.table.device) for c in columns),cold=cold))
        return tuple(torch.cat(batch).cpu() if batch[0] is not None else None
                     for batch in zip(*groups,strict=True))

    rows = torch.arange(n)
    with _isolated(base):
        # Reuse each source for both its bound and unbound target when needed.
        warm,cold,prior,after = run(rows,cold=True)
        other = torch.cat((torch.arange(n,len(CONDITIONS)*n),rows))
        # The final n rows have shuffled source effects and the same target.
        rest,_,old,new = run(other,append_shuffled=True)
        # Keep the analytical alignment and signed local correction. Remove
        # learned modulation on a private copy, including its temperature.
        original = net.transfer
        try:
            net.transfer = deepcopy(original)
            for parameter in net.transfer.parameters():
                parameter.zero_()
            fixed,_,_,_ = run(rows)
        finally:
            net.transfer = original
        no_paths,parent,_,_ = run(rows,paths=False,cold=True)
        net.skills = None
        no_bank,no_bank_cold,_,_ = run(rows,cold=True)
    base._check()

    arms = {}
    arms["remapped"] = _measure(warm,data,n,(prior,after,data.original_truth[:n]))
    for i,name in enumerate(CONDITIONS[1:]):
        select = slice(i*n,(i+1)*n)
        truth = data.original_truth[(i+1)*n:(i+2)*n]
        arms[name] = _measure(rest[select],data,n,(old[select],new[select],truth))
    for name,scores in (("shuffled",rest[-n:]),("no_binding",cold),("parent",parent),
                        ("fixed_binding",fixed),("no_paths",no_paths),("no_bank",no_bank),
                        ("no_bank_no_binding",no_bank_cold)):
        arms[name] = _measure(scores,data,n)
    lookup,hits = _lookup(data.source_x[:n],data.source_y[:n],data.target_x[:n],
                          data.target_y[:n],data.queries[:n])
    arms["lookup"] = dict(_measure(lookup,data,n),hits=hits)
    pairs = [(a,"no_binding") for a in (*CONDITIONS,"shuffled")]
    pairs += [("remapped",b) for b in ("unrelated","shuffled","parent","no_paths","lookup","fixed_binding")]
    pairs += [("no_bank","no_bank_no_binding"),("no_binding","parent")]
    return dict(seed=seed,n=n,families=data.families[:n],budgets=BUDGETS,queries=24,
                primary="Mean exact accuracy after 1, 2, 4 and 8 target observations.",
                arms=arms,paired={a+"_minus_"+b:_paired(arms,a,b) for a,b in pairs})
