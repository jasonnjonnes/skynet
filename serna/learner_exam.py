"""Transplant just the saved writer parameters onto pristine copies of one core."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file

from .base import load_base
from .learner_generations import Config, MODES, branch, key, transplant, _versions, _verify
from .learner_worlds import panel
from .learner_metrics import BUDGETS
from .pathway_exam import _arm
from .relay_exam import _restart
from .uncapped_study import pristine, fingerprint, save


def read(path):
    return json.loads(path.read_text())


def check_plan(folder):
    plan = read(folder/"plan.json")
    cfg = Config(**plan["config"])
    if read(folder/"sealed.json")["parent"]!=plan["parent"] or plan["modes"]!=list(MODES):
        raise ValueError("Practice lineages have not been sealed")
    for i in range(cfg.seeds):
        for width in (0,cfg.width):
            initial = None
            for mode in MODES:
                path = folder/f"{i}-{width}-{mode}"
                info = read(path/"training.json")
                initial = initial or info["initial"]
                if (info["parent"]!=plan["parent"] or info["initial"]!=initial or
                        (info["index"],info["width"],info["mode"])!=(i,width,mode)
                        or len(info["history"])!=cfg.generations
                        or len(info["hashes"])!=cfg.generations+1
                        or any(len(row["steps"])!=cfg.steps for row in info["history"])):
                    raise ValueError("Missing, misaligned or unmatched training arm")
                if mode=="fixed" and len(set(info["hashes"]))!=1:
                    raise ValueError("Fixed policy changed")
    return cfg,plan["parent"]


def attach(base,folder,cfg,i,width,mode,g):
    """Use only on a clean disposable parent. This is also the reload API."""
    if (width not in (0,cfg.width) or mode not in MODES or
            not 0<=i<cfg.seeds or not 0<=g<=cfg.generations):
        raise ValueError("Unknown transplant")
    path = folder/f"{i}-{width}-{mode}"
    meta = read(path/"training.json")
    if ((meta["parent"],meta["width"],meta["index"],meta["mode"])!=(base.identity,width,i,mode)
            or read(folder/"plan.json")["config"]!=vars(cfg)):
        raise ValueError("Different origin or setup")
    writer = branch(base,width,cfg,i)
    if fingerprint(writer)!=meta["initial"]:
        raise ValueError("Different writer initialization")
    transplant(writer,path/f"writer-{0 if mode=='fixed' else g}.safetensors",meta["hashes"][g])
    writer.requires_grad_(False)
    base._check()
    return writer


@torch.no_grad()
def forecast(net,table,x,y,q,other_x,other_y):
    """Every episode starts empty. There is no key or family argument."""
    x,y,q,other_x,other_y = [item.to(table.device) for item in (x,y,q,other_x,other_y)]
    state = net.empty(len(x))
    outputs = []
    last = 0
    for n in BUDGETS:
        state,_ = net.observe(state,x[:,last:n],y[:,last:n],table)
        outputs.append(net.predict(state,q,table))
        last = n
    resume = _restart(net,state.memory.slow)
    # The ordinary forecast is prior-only at zero observations. Isolate
    # durable weights explicitly, including after eight unrelated readings.
    slow = net.predict(resume,q,table,core=False)
    distracted,_ = net.observe(resume,other_x,other_y,table)
    fresh = _restart(net,distracted.memory.slow)
    interference = net.predict(fresh,q,table,core=False)
    result = dict(scores=torch.stack(outputs,1),slow=slow,interference=interference)
    if not all(t.isfinite().all() for t in result.values()):
        raise FloatingPointError("Invalid exam scores")
    return {k:v.detach().cpu().contiguous() for k,v in result.items()}


def inputs(cfg,i):
    # Interference comes from a separate device in the other alphabet.
    p = panel(key(cfg,i,"held-out"),cfg.exam_n,exam=True)
    n = len(p.x)
    d = panel(key(cfg,i,"interference"),(n+1)//2,exam=False)
    # Interleave distractor families so every even-sized exam family gets
    # half of each kind. Reverse the assignment across replicate seeds.
    order = torch.arange(len(d.x)).reshape(2,-1).roll(i%2,0).T.flatten()[:n]
    return p.x,p.y,p.q,d.x[order,:8],d.y[order,:8]


def schedule(cfg):
    # The frozen writer and each freshly initialized branch have exactly
    # the same starting parameters. Repeat fixed once to catch numeric drift.
    yield "fixed",0,True
    for mode in MODES[:-1]:
        for g in range(1,cfg.generations+1):
            yield mode,g,True
    yield "fixed",cfg.generations,True
    # Re-enable library and within-lesson fitter for deployment sensitivity.
    yield "fixed",0,False
    yield "loop",cfg.generations,False


def tag(i,width,mode,g,isolated=True):
    return f"{i}-{width}-{mode}-{g}"+("" if isolated else "-integrated")


@torch.no_grad()
def examine(base,folder):
    cfg,parent = check_plan(folder)
    if parent!=base.identity:
        raise ValueError("Wrong parent")
    versions = _versions(base)
    out = folder/"exam"
    out.mkdir()
    hashes = {}
    start = perf_counter()
    for i in range(cfg.seeds):
        public = inputs(cfg,i)
        # Keep the actual, capped active model as a reference.
        with _arm(base,False,True):
            baseline = forecast(base.net,base.table,*public)
        target = out/f"{i}-parent.safetensors"
        save_file(baseline,target)
        hashes[target.name] = sha256(target.read_bytes()).hexdigest()
        for width in (0,cfg.width):
            for mode,g,isolated in schedule(cfg):
                name = tag(i,width,mode,g,isolated)
                with pristine(base):
                    writer = attach(base,folder,cfg,i,width,mode,g)
                    saved = fingerprint(writer)
                    with _arm(base,False,isolated):
                        results = forecast(base.net,base.table,*public)
                    if fingerprint(writer)!=saved:
                        raise RuntimeError("Learning leaked into exam weights")
                _verify(base,versions)
                target = out/(name+".safetensors")
                save_file(results,target)
                hashes[target.name] = sha256(target.read_bytes()).hexdigest()
            print("Exam sealed for seed",i,"width",width,round(perf_counter()-start,1),"s",flush=True)
    save(out/"sealed.json",dict(parent=parent,seconds=perf_counter()-start,files=hashes))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    examine(load_base(args.base),args.output)
