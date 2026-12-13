"""Compare the frozen metaplastic parent with its group pathways switched on.

Both arms learn locally from the same visible observations. A separate
intervention copies *only* the incoming group links at an episode boundary.
There is no new cross-session learning rule or matching algorithm.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .base import load_base
from .custom import METAPLASTIC
from .hybrid_check import without_original
from .transfer_exam import BUDGETS, _measure
from .transfer_panels import CONDITIONS, panel
from .world_skills import WorldSkills


@contextmanager
def _arm(base, connected, stripped):
    """Change one switch on the same weights. Use private retrieval caches."""
    net, core = base.net, base.core
    if net.transfer is not None or base.metadata.get("writer_architecture") != METAPLASTIC:
        raise ValueError("Expected a metaplastic base without a relationship matcher")
    bank, flag = net.skills, core.group_paths
    try:
        core.group_paths = connected
        # None would turn the old within-task fitter back on in observe().
        net.skills = (WorldSkills(bank.space, memory=False, skills=False, compose=False)
                      if stripped else bank.rebind(bank.space))
        if stripped:
            with patch.object(net.circuits, "compose", side_effect=AssertionError("Unexpected fit")):
                yield
        else:
            yield
    finally:
        core.group_paths, net.skills = flag, bank


def _fresh(net, count, links=None):
    state = net.empty(count)
    if state.binding is not None:
        raise RuntimeError("Transfer matching is active")
    if links is None:
        return state
    if links.shape != state.native.pathways.shape:
        raise ValueError("One group matrix per independent target required")
    return replace(state, native=replace(state.native, pathways=links.clone()))


def _source(net, table, x, y, links=None):
    state = _fresh(net,len(x),links)
    for a,b in zip(x.split(8,1),y.split(8,1),strict=True):
        state,_ = net.observe(state,a,b,table)
    return getattr(state.native,"pathways",None)


def _target(net, table, x, y, q, links=None):
    state = _fresh(net,len(x),links)
    scores, summaries, contexts, writes = [], [], [], []
    start = 0
    for stop in BUDGETS:
        state,_ = net.observe(state,x[:,start:stop],y[:,start:stop],table)
        scores.append(net.predict(state,q,table))
        summaries.append(state.monitor.regions)
        contexts.append(state.context)
        writes.append(state.memory.fast)
        start = stop
    return {name:torch.stack(items,1).float().cpu() for name,items in
            (("scores",scores),("regional",summaries),("context",contexts),("writer",writes))}


def _scramble(links, groups, seed):
    # Keep the same strengths and region boundaries. Change group identity.
    rng = torch.Generator().manual_seed(seed)
    ix = torch.rand(links.shape[0],links.shape[1]//groups,groups,generator=rng).argsort(-1)
    order = (ix+torch.arange(ix.size(1))[None,:,None]*groups).flatten(1).to(links.device)
    return links.gather(1,order[:,:,None].expand_as(links)).gather(
        2,order[:,None,:].expand_as(links))


def _grade(data, n, readings):
    """Grading is the first place that sees the answer key and active outputs."""
    arms, contrasts = {}, {}
    for name,obs in readings.items():
        scores = obs["scores"]
        result = _measure(scores,data,n)
        loss = F.softplus(-data.truth[:n,None].double()*scores.double())
        result["loss"] = float(loss.mean())
        arms[name] = result
    pairs = [(name,"base") for name in readings if name!="base"]
    pairs += [(name,"reset") for name in readings if name not in ("base","reset")]
    if "unrelated" in readings:
        pairs += [("remapped","unrelated"),("remapped","scrambled"),("remapped","repeat")]
    for a,b in pairs:
        left, right = readings[a], readings[b]
        # Resolve ties from integer answer counts, including different budgets.
        delta = (torch.tensor(arms[a]["world_exact"],dtype=torch.double)
                 - torch.tensor(arms[b]["world_exact"],dtype=torch.double))
        counts = (delta*data.queries.shape[1]).round().long()
        flip = (left["scores"]>0)!=(right["scores"]>0)
        contrasts[a+"_vs_"+b] = dict(
            counts=counts.tolist(), flipped=int(flip.sum()), changed_rows=int(flip.any(-1).sum()),
            peak={k:float((left[k]-right[k]).abs().max()) for k in left})
    return dict(arms=arms, contrasts=contrasts, n=n, probes=data.queries.shape[1])


def _diagnostics(links):
    return dict(nonzero_mean=float((links!=0).sum((1,2)).float().mean()),
                mean_abs=float(links.abs().mean()),maximum=float(links.abs().max()))


@torch.no_grad()
def paired(base, seed, n=10, *, stripped=False):
    """The original paired panels. Never pass condition tags or keys to Serena."""
    base._check()
    net,table = base.net,base.table
    data = panel(seed,n,exam=True,bits=net.bits)
    a,b,x,y,q = [v[:n].to(table.device) for v in
                 (data.source_x,data.source_y,data.target_x,data.target_y,data.queries)]
    out, links_used = {}, {}
    with _arm(base,False,stripped):
        _source(net,table,a,b)
        out["base"] = _target(net,table,x,y,q)
        out["base_repeat"] = _target(net,table,x,y,q)
    with _arm(base,True,stripped):
        out["reset"] = _target(net,table,x,y,q)
        conditions = ("remapped","unrelated") if stripped else (*CONDITIONS,"shuffled")
        for name in conditions:
            if name=="shuffled":
                source_y = data.shuffled_y[:n]
            else:
                lo = CONDITIONS.index(name)*n
                source_y = data.source_y[lo:lo+n]
            links = _source(net,table,a,source_y.to(table.device))
            links_used[name] = _diagnostics(links)
            out[name] = _target(net,table,x,y,q,links)
            if name=="remapped":
                scrambled = _scramble(links,base.core.config.skills,seed)
                out["scrambled"] = _target(net,table,x,y,q,scrambled)
                out["repeat"] = _target(net,table,x,y,q,links)
    # Keep exact duplicates to measure numerical noise at the decision boundary.
    # They are controls and never count as additional independent targets.
    base._check()
    return dict(seed=seed,inputs=links_used,**_grade(data,n,out))


@torch.no_grad()
def sequence(base, seed=732185, *, size=24, batches=4, n=10):
    """Carry one matrix through fixed-order experience, never select a source."""
    base._check()
    net,table = base.net,base.table
    sources = panel(seed,size,exam=False,bits=net.bits)
    a,b = (v[:size].to(table.device) for v in (sources.source_x,sources.source_y))
    runs = []
    for connected in (False,True):
        with _arm(base,connected,False):
            links = None
            for i in range(size):
                links = _source(net,table,a[i:i+1],b[i:i+1],links)
            if connected:
                diagnostics = _diagnostics(links)
                carry = links.expand(n,-1,-1)
            for j in range(batches):
                data = panel(seed+10+j,n,exam=True,bits=net.bits)
                x,y,q = [v[:n].to(table.device) for v in
                         (data.target_x,data.target_y,data.queries)]
                if not connected:
                    runs.append({"base":_target(net,table,x,y,q)})
                else:
                    runs[j]["reset"] = _target(net,table,x,y,q)
                    runs[j]["history"] = _target(net,table,x,y,q,carry)
                    runs[j] = dict(seed=seed+10+j,**_grade(data,n,runs[j]))
    base._check()
    return dict(source_seed=seed,sources=size,links=diagnostics,panels=runs)


def summarize(rows):
    queries = rows[0]["probes"]
    arms, contrasts = {}, {}
    for name in rows[0]["arms"]:
        scores = [r["arms"][name] for r in rows]
        arms[name] = dict(early=mean(s["early"] for s in scores),
                          exact=[mean(v) for v in zip(*(s["exact"] for s in scores))],
                          loss=mean(s["loss"] for s in scores),
                          active=[mean(v) for v in zip(*(s["active"] for s in scores))])
    for key in rows[0]["contrasts"]:
        trials = [r["contrasts"][key] for r in rows]
        totals = [sum(d[:-1]) for t in trials for d in t["counts"]]
        contrasts[key] = dict(
            early=mean(totals)/queries/(len(BUDGETS)-1),
            wins=sum(d>0 for d in totals), ties=totals.count(0), losses=sum(d<0 for d in totals),
            changed_rows=sum(t["changed_rows"] for t in trials),
            flipped=sum(t["flipped"] for t in trials),
            peak={k:max(t["peak"][k] for t in trials) for k in trials[0]["peak"]})
    return dict(arms=arms,contrasts=contrasts,targets=sum(r["n"] for r in rows))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--text-output",type=Path,help="Also run the independent text probe")
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.text_output and (args.text_output.exists() or args.text_output.resolve()==args.output.resolve()):
        raise ValueError("Use a separate new text report")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True, warn_only=True)
    with without_original(), patch("serna.base._new_transfer",
                                   side_effect=AssertionError("Unexpected transfer module")):
        base = load_base(args.base)
        if base.net.transfer is not None or not base.core.group_paths:
            raise ValueError("Reopen a stand-alone pathway generation")
        print("Loaded pathway checkpoint",base.identity,base.table.device,flush=True)
        versions = [(t,t._version) for m in (base.core,base.net)
                    for t in (*m.parameters(),*m.buffers())]
        report = dict(status=base.status(), parent=base.metadata["base_parent"],
                      budgets=BUDGETS, summary={})
        for name in ("paired","stripped"):
            rows = []
            for seed in range(912437,912441):
                row = paired(base,seed,stripped=name=="stripped")
                print(name,seed,{k:round(a["early"],6) for k,a in row["arms"].items()},flush=True)
                rows.append(row)
            report[name] = rows
            report["summary"][name] = summarize(rows)
        report["sequence"] = sequence(base)
        report["summary"]["sequence"] = summarize(report["sequence"]["panels"])
        base._check()
        if any(t._version!=v for t,v in versions):
            raise RuntimeError("An evaluation altered persistent weights or buffers")
        with args.output.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
        for name,group in report["summary"].items():
            print(name,group["contrasts"].get("remapped_vs_base",
                  group["contrasts"].get("history_vs_base")),flush=True)
        if args.text_output:
            from .pathway_text import run
            run(base,args.text_output)


if __name__=="__main__":
    main()
