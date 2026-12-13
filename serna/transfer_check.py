"""Reopen a transfer checkpoint and evaluate it without training on test inputs."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from .base import load_base, POINTER, activate, verify_files
from .base_check import compare
from .hybrid_check import without_original
from .transfer_exam import examine
from .transfer_panels import panel


def summarize(results):
    arms = {}
    for name in results[0]["arms"]:
        scores = [r["arms"][name] for r in results]
        arms[name] = dict(early=mean(a["early"] for a in scores),
                          exact=[mean(v) for v in zip(*(a["exact"] for a in scores))],
                          active=[mean(v) for v in zip(*(a["active"] for a in scores))])
    paired = {}
    for name in results[0]["paired"]:
        groups = [a["paired"][name] for a in results]
        deltas = [d for a in groups for d in a["per_world"]]
        paired[name] = dict(mean=mean(deltas),se=stdev(deltas)/len(deltas)**.5,
                            wins=sum(d>0 for d in deltas),losses=sum(d<0 for d in deltas),
                            per_seed=[a["early"] for a in groups])
    return dict(arms=arms,paired=paired,targets=sum(r["n"] for r in results))


@torch.no_grad()
def inquiry(base, seed):
    """Choose among unobserved inputs with no exam supervision."""
    net,table = base.net,base.table
    sample = panel(seed,1,exam=True,bits=net.bits)
    a,b,x,y = [v[:1].to(table.device) for v in (sample.source_x,sample.source_y,
                                                sample.target_x,sample.target_y)]
    source,_ = net.observe(net.empty(1),a,b,table)
    warm,_ = net.observe(net.transfer_from(source),x[:,:4],y[:,:4],table)
    offer = x[:,4:]
    before = net.transfer.curiosity
    try:
        net.transfer.curiosity = False
        _,cold = net.options(warm,offer,table)
        net.transfer.curiosity = True
        _,assisted = net.options(warm,offer,table)
    finally:
        net.transfer.curiosity = before
    without = replace(warm,native=replace(warm.native,pathways=torch.zeros_like(warm.native.pathways)))
    observed,_ = net.observe(warm,x[:,4:5],y[:,4:5],table)
    ablated,_ = net.observe(without,x[:,4:5],y[:,4:5],table)
    return dict(seed=seed,changed=float((assisted-cold).abs().max()),
                choice_changed=bool(assisted.argmax()!=cold.argmax()),
                path_max=float(warm.native.pathways.abs().max()),
                recurrence=float((ablated.native.recurrence-observed.native.recurrence).abs().max()))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seeds",type=int,default=4)
    cli.add_argument("--n",type=int,default=10)
    cli.add_argument("--exercise",action="store_true",help="Also verify live learning on a disposable copy")
    cli.add_argument("--activate",action="store_true")
    args = cli.parse_args()
    if args.output.exists() or args.seeds<1 or args.n<2:
        raise ValueError("Use a new report and positive test budget")
    torch.set_num_threads(3)
    prior = POINTER.read_bytes()
    with without_original():
        base = load_base(args.base)
        if not base.net.transfer or not base.metadata.get("transfer_practice"):
            raise RuntimeError("Expected a practiced transfer checkpoint")
        print("Reopened",base.identity,base.table.device,flush=True)
        report = dict(status=base.status(),parent=base.metadata["base_parent"],
                      practice=base.metadata["transfer_practice"])
        versions = [(v,v._version) for v in [*base.net.parameters(),*base.net.buffers(),*base.core.parameters()]]
        results = []
        for seed in range(912437,912437+args.seeds):
            results.append(examine(base,seed,n=args.n))
            print(seed,{k:round(v["early"],4) for k,v in results[-1]["arms"].items()},flush=True)
        report.update(panels=results,summary=summarize(results))
        print("Means",report["summary"]["arms"],flush=True)
        report["inquiry"] = [inquiry(base,s) for s in range(513984,513989)]
        print("Inquiry",report["inquiry"],flush=True)
        if any(v._version!=old for v,old in versions):
            raise RuntimeError("Exam changed a persistent tensor")
        report["regression"] = compare(base,base.root.parent,POINTER.parent)
        print("Reproduction",report["regression"],flush=True)
        if not report["regression"]["language_match"]:
            raise RuntimeError("Language reproduction failed")
    with args.output.open("x") as f:
        json.dump(report,f,allow_nan=False,indent=2)
    if args.exercise:
        from .transfer_live import exercise
        from .transfer_library_exam import automatic
        with without_original():
            bank = automatic(base)
            with args.output.with_suffix(".bank.json").open("x") as f:
                json.dump(bank,f,allow_nan=False,indent=2)
            live = exercise(base)
        with args.output.with_suffix(".live.json").open("x") as f:
            json.dump(live,f,allow_nan=False,indent=2)
        print("Live",live,flush=True)
    if args.activate:
        paired = report["summary"]["paired"]
        if ((args.exercise and bank["trained"]["early"]<bank["cold"]["early"]) or
                paired["remapped_minus_parent"]["mean"]<=0 or
                mean(paired[k+"_minus_no_binding"]["mean"] for k in
                     ("remapped","partial","misleading","unrelated"))<=0):
            print("Kept original parent. No overall early transfer advantage.",flush=True)
            return
        # Activation is explicit and requires the original parent still being active.
        if (json.loads(prior)["identity"]!=report["parent"]
            or verify_files(base.root)["identity"]!=base.identity or POINTER.read_bytes()!=prior):
            raise RuntimeError("Unexpected active generation or artifact change")
        activate(base)
        print("Selected",base.root,flush=True)


if __name__=="__main__":
    main()
