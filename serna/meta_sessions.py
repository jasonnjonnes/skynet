"""Eight resets in the same environment with stable and changing laws."""
from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .base import _digest
from .hybrid_comparison import panel
from .hybrid_writer import HybridWriter
from .meta_study import _read, _reset, mean_gates, freeze
from .metaplastic import MetaWriter
from .subconscious import forecast


def series(seed,n):
    """Use 32 observations and reserve the final 24 rows strictly for scoring."""
    a,k = panel(seed,n,exam=True)
    # Restore the A rule for all support rows before creating each trajectory.
    first = a.corrections.clone()
    idx = k.active[:,None,:1].expand(-1,8,-1)
    first.scatter_(-1,idx,-first.gather(-1,idx))
    cues = torch.cat((a.cues,a.replacement,a.queries[:,:8]),1)
    original = torch.cat((a.observations,first,k.first[:,:8]),1)
    alternate = original.clone()
    for begin in (8,24):
        group = alternate[:,begin:begin+8]
        group.scatter_(-1,idx,-group.gather(-1,idx))
    queries = a.queries[:,8:]
    observations = (cues.repeat(2,1,1),torch.cat((original,alternate)),queries.repeat(2,1,1))
    return observations,(k.first[:,8:],k.second[:,8:],k.active)


@torch.no_grad()
def run(model,cues,labels,queries,*,reset=False):
    state = model.empty(len(cues),labels.size(-1),cues.size(-1))
    predictions = []
    for x,y in zip(cues.split(4,dim=1),labels.split(4,dim=1),strict=True):
        state,_ = _read(model,state,x,y,())
        state = _reset(model,state,reset)
        predictions.append(forecast(state.fast,queries))
    return torch.stack(predictions,1)


def grade(predictions,original,changed,active):
    if not predictions.isfinite().all():
        raise FloatingPointError("Invalid session predictions")
    a,b = predictions.chunk(2)
    keys = torch.stack([original,original,changed,changed]*2,1)
    fixed = ((a>0)==(original[:,None]>0))
    varying = ((b>0)==(keys>0))
    selected = varying.gather(-1,active[:,None,None].expand(-1,8,original.size(1),-1))
    return dict(stable_exact=fixed.all(-1).double().mean((0,2)),
                changing_exact=varying.all(-1).double().mean((0,2)),
                changed=selected[...,0].double().mean((0,2)),
                preserved=selected[...,1:].double().mean((0,2,3)))


def compare(study):
    plan = json.loads((study/"plan.json").read_text())
    seeds = list(range(9886127,9886139))
    tests = [series(seed,6) for seed in seeds]
    results = {}
    for name in ("parent","control","hybrid","clear_history","fixed_gates"):
        stem = name if name in ("parent","control") else "hybrid"
        model = MetaWriter() if stem=="hybrid" else HybridWriter()
        path = study/(stem+".safetensors")
        if _digest(path)!=plan["sha256"][stem]:
            raise ValueError("Mismatched practice checkpoint")
        model.load_state_dict(load_file(path))
        model.eval().requires_grad_(False)
        with (freeze(model,mean_gates(model,plan["seed"])) if name=="fixed_gates" else nullcontext()):
            scores = [grade(run(model,*data,reset=name=="clear_history"),*key) for data,key in tests]
        avg = {k:torch.stack([s[k] for s in scores]).mean(0).tolist() for k in scores[0]}
        results[name] = dict(average=avg,by_seed=[{k:v.tolist() for k,v in s.items()} for s in scores])
        print(name,{k:[round(x*100,1) for x in v] for k,v in avg.items()},flush=True)
    (study/"sessions.json").write_text(json.dumps(dict(seeds=seeds,worlds=24*len(seeds),arms=results),
                                                   indent=2,allow_nan=False))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    torch.set_num_threads(2)
    compare(cli.parse_args().study)
