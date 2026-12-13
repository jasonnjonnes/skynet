"""Post-hoc intervention. Independently toggle current and former inlets."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from .base import load_base
from .group_study import restore
from .pathway_exam import _arm
from .relay_exam import twins, COUNT, _probe, _read
from .relay_report import _linear
from .relay_tables import predictions
from .relay_world import panel, SEEDS, _changes
from .uncapped_study import pristine, save

BACKGROUNDS = 4


def intervention(p,seed):
    """A full factorial per background. Reject any previous input or probe."""
    rng = torch.Generator().manual_seed(seed + 183731)
    configs = torch.tensor(list(product((-1.,1.),repeat=5)))
    other = torch.tensor(list(product((-1.,1.),repeat=7)))
    result,keys = [],[]
    for i in range(len(p.active)):
        a,b,s,out = p.roles["aligned"][i].tolist()
        c,d = p.roles["new_inlets"][i,:2].tolist()
        varied = [a,b,s,c,d]
        rest = sorted(set(range(12))-set(varied))
        old = torch.cat([p.target_x[i],p.queries[i],*[z[0][i] for z in p.source.values()]])
        used = {tuple(row) for row in old[:,rest].tolist()}
        backgrounds = [v for v in other[torch.randperm(len(other),generator=rng)]
                       if tuple(v.tolist()) not in used]
        x = torch.empty(BACKGROUNDS,32,12)
        x[:,:,rest] = torch.stack(backgrounds[:BACKGROUNDS])[:,None]
        x[:,:,varied] = configs
        result.append(x.flatten(0,1))
        keys.append(_changes(result[-1],[a,b,s,out])[:,:,out])
    return torch.stack(result),torch.stack(keys)


def measure(scores,key):
    """Vary one sensor while all 11 others stay fixed."""
    y = (scores>0).reshape(len(key),2,BACKGROUNDS,2,2,2,2,2)
    correct = y==(key>0).reshape_as(y)
    def influence(indices):
        return sum(float((y!=y.flip(i)).double().mean()) for i in indices)/len(indices)
    full = correct.all((3,4,5))
    return dict(accuracy=float(correct.double().mean()),complete=int(full.sum()),
                total=full.numel(),all_32=int(full.all((3,4)).sum()),
                new_flip=influence((3,4)),old_flip=influence((6,7)),mode_flip=influence((5,)))


@torch.no_grad()
def _forecast(base,p,q):
    table,net = base.table,base.net
    n = len(q)
    device = table.device
    probes = twins(q).flatten(0,1).to(device)
    out = {}
    for layout in ("new_inlets","aligned","empty"):
        if layout=="empty":
            weights = torch.zeros_like(weights)
        else:
            sx,sy = p.source[layout]
            weights,_ = _read(net,table,twins(sx).flatten(0,1).to(device),
                              sy.flatten(0,1).to(device),probes)
        scores = _probe(net,table,weights,twins(p.target_x).flatten(0,1).to(device),
                        p.target_y.flatten(0,1).to(device),probes,budgets=(1,2,4))["4"]
        out[layout] = scores.cpu().float().unflatten(0,(n,2))
    return out


def run(base,overlays,folder):
    plan = json.loads((folder/"plan.json").read_text())
    if plan["parent"]!=base.identity or not (folder/"complete.json").is_file():
        raise ValueError("Use the completed parent exam")
    target = folder/"interventions"
    target.mkdir()
    panels = [panel(seed,COUNT) for seed in SEEDS]
    queries,keys = zip(*(intervention(p,s) for p,s in zip(panels,SEEDS,strict=True)),strict=True)
    answers = {}
    for name in ("base","connected","connected_isolated"):
        mode = name.split("_")[0]
        manifest = json.loads((overlays/(mode+".json")).read_text())
        if manifest["sha256"]!=plan["overlays"][int(mode=="connected")]:
            raise ValueError("Different overlay")
        with pristine(base):
            restore(base,overlays,mode)
            with _arm(base,mode=="connected",name.endswith("_isolated")):
                for p,q in zip(panels,queries,strict=True):
                    for k,scores in _forecast(base,p,q).items():
                        answers.setdefault(name+"."+k,[]).append(scores)
        print("Completed intervention",name,flush=True)
    for p,q in zip(panels,queries,strict=True):
        for k in ("new_inlets","aligned","empty"):
            sx,sy = p.source[k] if k!="empty" else (p.target_x[:,:0],p.target_y[:,:,:0])
            x = twins(torch.cat([sx,p.target_x[:,:4]],1)).flatten(0,1)
            y = torch.cat([sy,p.target_y[:,:,:4]],2).flatten(0,1)
            z = twins(q).flatten(0,1)
            items = predictions(x,y,z)
            items["linear"] = _linear(x,y,z)
            for method,scores in items.items():
                answers.setdefault(method+"."+k,[]).append(scores.unflatten(0,(len(q),2)))
    data = {name:torch.cat(v) for name,v in answers.items()}
    save_file(data,target/"scores.safetensors")
    active = torch.cat([p.active for p in panels])
    truth = torch.cat(keys)
    report = {k:measure(v[torch.arange(len(active)),:,:,active],truth) for k,v in data.items()}
    save(target/"summary.json",report)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("base","overlays","output"):
        cli.add_argument("--"+arg,type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    run(load_base(args.base),args.overlays,args.output)
