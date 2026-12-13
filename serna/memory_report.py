"""Grade committed predictions. All hidden wiring and answers stay on this side."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file
import torch

from .continuous_report import _grade, _summary
from .continuous_worlds import curriculum, SEEDS
from .memory_pilot import BUDGETS, HAZARD, LANES, MODES, REPEATS
from .uncapped_study import save


def _read(p):
    return json.loads(p.read_text())


def _load(root, index, mode):
    name = f"{index}-{mode}"
    path = root/(name+".safetensors")
    log = _read(root/(name+".json"))
    if (sha256(path.read_bytes()).hexdigest()!=log["checksum"] or log["initial"]==log["final"]
            or len(log["history"])!=18):
        raise ValueError("Incomplete or changed run")
    for i,row in enumerate(log["history"],1):
        if (row["readings"],row["events"],row["adam_step"])!=(16*i,5*i,i):
            raise ValueError("Discontinuous run")
    values = load_file(path)
    shapes = dict(scores=(18,LANES,len(BUDGETS),32,12),revisit=(15,LANES,2,32,12),
                  spans=(18,LANES),bias=(18,LANES,12))
    if any(values[k].shape!=v or not values[k].isfinite().all() for k,v in shapes.items()):
        raise ValueError("Invalid forecast record")
    return log["initial"],values


def _revisit(scores,world):
    # Select the old world's focal output only once forecasts are sealed.
    focal = scores[torch.arange(len(scores)),:,:,world.active[:,0]]
    answer = world.truth[torch.arange(len(scores)),:,world.active[:,0]]
    return ((focal>0)==(answer[:,None]>0)).double().mean((0,2)).tolist()


def _runs(root):
    plan = _read(root/"plan.json")
    if (plan["parent"]!=_read(root/"sealed.json")["parent"] or plan["lanes"]!=LANES or
            plan["modes"]!=list(MODES) or plan["seeds"] not in (list(SEEDS[:REPEATS]),list(SEEDS[REPEATS:])) or
            plan["hazard"]!=HAZARD or plan["budgets"]!=list(BUDGETS) or plan["writer_width"]!=2048):
        raise ValueError("Unmatched pilot")
    runs = {mode:[] for mode in MODES}
    for seed in plan["seeds"]:
        index = SEEDS.index(seed)
        worlds = curriculum(index,lanes=LANES)
        first = None
        for mode in MODES:
            initial,values = _load(root,index,mode)
            first = first or initial
            if initial!=first:
                raise ValueError("Different starting policies")
            rows = dict(analog=[],source=[],challenge=[])
            for i,w in enumerate(worlds):
                row = _grade(values["scores"][i],w.truth,w.active)
                row.update(arrival=row["curve"][0],final=row["curve"][-1],
                           span=float(values["spans"][i].mean()),
                           bias=float(values["bias"][i,torch.arange(LANES),w.active[:,0]].mean()))
                if i<15:
                    row["uncued"],row["reminded"] = _revisit(values["revisit"][i],w)
                rows[w.stage].append(row)
            runs[mode].append(rows)
    return plan,runs


def summarize(root, replication=None):
    plan,runs = _runs(root)
    if replication is not None:
        other,second = _runs(replication)
        if (plan["seeds"]+other["seeds"]!=list(SEEDS) or
                dict(other,seeds=plan["seeds"])!=plan):
            raise ValueError("Expected both halves of the same experiment")
        plan = dict(plan,seeds=list(SEEDS))
        for key in runs:
            runs[key].extend(second[key])
    metrics,retention,paired = {},{},{}
    for mode in MODES:
        online = [{stage:[{k:v for k,v in r.items() if k not in ("uncued","reminded")}
                          for r in rows] for stage,rows in seed.items()} for seed in runs[mode]]
        metrics[mode] = _summary(online)
        retention[mode] = {}
        for stage in metrics[mode]:
            early = [r for seed in runs[mode] for r in seed[stage][:5]]
            retention[mode][stage] = dict(after_four=mean(r["curve"][3] for r in early),
                **{k:mean(r[k] for r in early) for k in ("final","uncued","reminded")})
    for stage in metrics["lifetime"]:
        paired[stage] = {}
        for key in ("early","lift","final","constant_rate"):
            def late(seed):
                return mean(r[key] for r in seed[stage][-2:])
            paired[stage][key] = [late(new)-late(old) for old,new in
                                    zip(runs["lifetime"],runs["inferred"],strict=True)]
    return dict(plan=plan,metrics=metrics,retention=retention,late_paired=paired,by_run=runs)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--replication",type=Path)
    args = cli.parse_args()
    root = args.root
    torch.set_num_threads(2)
    report = summarize(root,args.replication)
    save(root/("combined.json" if args.replication else "results.json"),report)
    for mode,summary in report["metrics"].items():
        print(mode, "early gain by round", [round(100*v["lift"],2) for v in summary["analog"]["blocks"]])
