"""Read-only regional relay experiment. Save predictions before opening the key."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file

from .base import load_base
from .group_study import restore
from .pathway_exam import _arm
from .relay_world import panel, BUDGETS, LAYOUTS, SEEDS
from .uncapped_study import pristine, fingerprint, save

ARMS = ("parent","base","connected","base_isolated","connected_isolated")
COUNT = 8


def twins(t):
    return t[:,None].expand(-1,2,*t.shape[1:])


def _restart(net, slow):
    """Intervene on only the local synaptic matrices. Reset every other field."""
    state = net.empty(len(slow))
    if state.binding is not None or state.memory.slow.shape!=slow.shape:
        raise RuntimeError("Unexpected matcher or bad reset shape")
    return replace(state,memory=replace(state.memory,slow=slow.clone(),fast=slow.clone()))


def _read(net, table, x, y, q):
    state = net.empty(len(x))
    for a,b in zip(x.split(8,1),y.split(8,1),strict=True):
        state,_ = net.observe(state,a,b,table)
    return state.memory.slow.clone(), net.predict(state,q,table)


def _probe(net, table, slow, x, y, q, *, budgets=BUDGETS):
    state = _restart(net,slow)
    out = {"local":net.predict(state,q,table,core=False)}
    last = 0
    for stop in budgets:
        if stop:
            state,_ = net.observe(state,x[:,last:stop],y[:,last:stop],table)
        out[str(stop)] = net.predict(state,q,table)
        last = stop
    return out


@torch.no_grad()
def trial(net,table,source,x,y,queries):
    """Only before/after readings and unlabeled probes cross this boundary."""
    n = len(x)
    def stack(t):
        return torch.cat(t).flatten(0,1).to(table.device)
    q = twins(queries)
    # Physical position changes only in the environment. The writer receives
    # no wiring identifiers and makes no transformations between layouts.
    learned,live = _read(net,table,stack([twins(source[k][0]) for k in LAYOUTS]),
                          stack([source[k][1] for k in LAYOUTS]),stack([q]*len(LAYOUTS)))
    learned = learned.unflatten(0,(len(LAYOUTS),n,2))
    results = {"live":live[:2*n].unflatten(0,(n,2)).cpu().float()}
    cases = {"empty":torch.zeros_like(learned[0])}
    for layout,weights in zip(LAYOUTS,learned,strict=True):
        cases[layout] = weights
        cases[layout+"_swap"] = weights.flip(1)
    names = list(cases)
    for start in range(0,len(names),4):
        block = names[start:start+4]
        # The two conventions always get identical calibration through eight.
        # The final eight observations reveal the actual target convention.
        scores = _probe(net,table,stack([cases[k] for k in block]),
                        stack([twins(x)]*len(block)),stack([y]*len(block)),stack([q]*len(block)))
        for step,logits in scores.items():
            rows = logits.float().cpu().unflatten(0,(len(block),n,2))
            for k,v in zip(block,rows,strict=True):
                results[k+"."+step] = v.contiguous().clone()
    if not all(t.isfinite().all() for t in results.values()):
        raise FloatingPointError("Nonfinite world predictions")
    return results


@torch.no_grad()
def run(base, overlays, folder):
    base._check()
    if base.net.bits!=12:
        raise ValueError("The relay world requires the native 12-bit interface")
    manifests = [json.loads((overlays/(name+".json")).read_text()) for name in ("base","connected")]
    a,b = manifests
    if (any(r["signal"]!="paired" or not r["uncapped"] or r["parent"]!=base.identity
            for r in manifests) or a["seed"]!=b["seed"] or
            [h["lesson"] for h in a["history"]]!=[h["lesson"] for h in b["history"]]):
        raise ValueError("Mismatched writer practice")
    folder.mkdir(parents=True,exist_ok=False)
    fixed = [(p,p._version) for m in (base.core,base.net) for p in (*m.parameters(),*m.buffers())]
    save(folder/"plan.json",dict(parent=base.identity,overlays=[a["sha256"],b["sha256"]],
         seeds=SEEDS,count=COUNT,arms=ARMS,budgets=BUDGETS,primary="new_inlets.4"))
    start = perf_counter()
    for label in ARMS:
        with pristine(base):
            name = label.split("_")[0]
            if name!="parent":
                restore(base,overlays,name)
            before = fingerprint(base.net.writer)
            print("Starting",label,before[:12],flush=True)
            with _arm(base,name=="connected",label.endswith("_isolated")):
                for seed in SEEDS:
                    p = panel(seed,COUNT)
                    scores = trial(base.net,base.table,p.source,p.target_x,p.target_y,p.queries)
                    save_file(scores,folder/f"{label}-{seed}.safetensors")
                    print(label,seed,round(perf_counter()-start,1),"sec",flush=True)
            if before!=fingerprint(base.net.writer):
                raise RuntimeError("World experience leaked into persistent writer")
        if any(p._version!=v for p,v in fixed):
            raise RuntimeError("Parent changed during world exam")
    base._check()
    save(folder/"complete.json",dict(seconds=perf_counter()-start,parent=base.identity))


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("base","overlays","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    run(load_base(args.base),args.overlays,args.output)


if __name__=="__main__":
    main()
