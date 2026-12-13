"""Independent visits after repeat-aware sleep. Freeze the original exploration trace too."""
import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .latent_world import World, ACTIONS, SIZE
from .retention_probe import dump
from .world_memory import bind, Memory, PlasticWriter
from .world_exam import transplant
from .world_sleep import SEEDS, CYCLES
from .world_walk import scenarios, play, score, BUDGETS


def replay(writer,states,actions,traces,*,skip=False):
    """Replay recorded transitions without access to the underlying world."""
    memory = Memory.empty(states)
    rows = torch.arange(len(states))
    history = {0:memory}
    # Only the skip control uses an extra table of previously seen triples.
    visited = torch.zeros(len(states),SIZE,ACTIONS,SIZE,dtype=torch.bool) if skip else None
    for i,(source,action,destination,_) in enumerate(traces,1):
        key = bind(states[rows,source],actions[rows,action])
        proposed = writer(memory,key,states[rows,destination])
        if skip:
            old = visited[rows,source,action,destination][:,None,None]
            proposed = Memory(torch.where(old,memory.weights,proposed.weights),
                              torch.where(old,memory.trace,proposed.trace))
            visited[rows,source,action,destination] = True
        memory = proposed
        if i in BUDGETS:
            history[i] = memory
    return history


@torch.inference_mode()
def run(root):
    sensor = load_file(root/"sensor.safetensors")
    specs,states,actions,starts = scenarios(root,sensor,fresh=True)
    results = {k:[] for k in ("original","skip","replay","active")}
    observations = {}
    for seed in SEEDS:
        original = transplant(root,seed,len(CYCLES),"cpu")
        newer = PlasticWriter().eval().requires_grad_(False)
        newer.load_state_dict(load_file(root/f"repeat-{seed}.safetensors"))
        def walk(writer):
            return play(writer,[World(*s) for s in specs],states,actions,starts,"curious")
        trace,history = walk(original)
        new_trace,new_history = walk(newer)
        for tag,events in (("original",trace),("active",new_trace)):
            observations[f"{tag}-{seed}"] = torch.stack([torch.stack(v[:3],1) for v in events],1).tolist()
        keep = replay(original,states,actions,trace,skip=True)
        after = replay(newer,states,actions,trace)
        for name,events,mem in (("original",trace,history),("skip",trace,keep),
                                ("replay",trace,after),("active",new_trace,new_history)):
            result = score(specs,states,actions,events,mem)
            if not torch.isfinite(result).all():
                raise ArithmeticError("Nonfinite metrics")
            results[name].append(result)
    data = {k:torch.stack(v) for k,v in results.items()}
    summary = {}
    rng = np.random.default_rng(6135)
    picks = rng.integers(len(specs)//3,size=(5000,len(specs)//3,3))*3+np.arange(3)
    for key,values in data.items():
        diff = (values-data["original"])[:,:,-1,1].mean(0).numpy()
        interval = np.quantile(diff[picks].mean((1,2)),[.025,.975])
        summary[key] = dict(mean=values.mean((0,1)).tolist(),by_seed=values[:,:,-1,1].mean(1).tolist(),
                            paired_48=[float(diff.mean()),*interval.tolist()])
        print(key,[round(100*v[1],2) for v in summary[key]["mean"]],
              "48-step diff",summary[key]["paired_48"],flush=True)
    dump(root/"repeat-walk-log.json",dict(specs=specs,traces=observations))
    dump(root/"repeat-walk.json",dict(budgets=BUDGETS,results=summary))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    torch.set_num_threads(3)
    run(p.parse_args().store)
