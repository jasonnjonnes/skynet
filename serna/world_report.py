"""Summarize the fixed multi-generation comparison over independent worlds."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from .retention_probe import dump
from .world_exam import PER_FAMILY, TEST_FAMILIES
from .world_sleep import BUDGETS, CYCLES, SEEDS


def ratio(num,den):
    return np.divide(num,den,out=np.zeros_like(num),where=den>0)


def summarize(records):
    arms = ["g"+str(i) for i in range(len(CYCLES)+1)]
    last = arms[-1]
    seeded = arms+["gain","shuffle","static","reset","single"]
    controls = ["none","hebb","delta","ridge","lookup"]
    summary = {}
    paired = {}
    def values(name,metric=""):
        if name in controls:
            return records[name+metric].double().numpy()[None]
        return np.stack([records[f"{name}-{s}"+metric].double().numpy() for s in SEEDS])
    for name in seeded+controls:
        data = values(name)
        raw = data[...,0] # seed x world x budget x length
        long = raw[:,:,:,2:].mean(-1)
        world = long.mean((0,2))
        paired[name] = world
        curve = long.mean((0,1))
        full = raw[:,:,-1,:].mean((0,1))
        matches = data[:,:,:,2:,1].sum((0,1,3))
        support = data[:,:,:,2:,2].sum((0,1,3))
        total = raw[:,:,:,2:].sum((0,1,3))
        n = np.prod([raw.shape[0],raw.shape[1],2])
        crossing = next((b for b,s in zip(BUDGETS,curve) if s>=.80),None)
        summary[name] = dict(mean=float(world.mean()),curve=curve.tolist(),endpoint=full.tolist(),
                             first_80=crossing,by_seed=long.mean((1,2)).tolist(),
                             covered=ratio(matches,support).tolist(),coverage=(support/n).tolist(),
                             uncovered=ratio(total-matches,n-support).tolist(),
                             families={f:float(world[j::len(TEST_FAMILIES)].mean())
                                       for j,f in enumerate(TEST_FAMILIES)})
        if name in (last,"gain","delta","ridge"):
            ret = values(name,"/retention").mean((0,1))
            moved = values(name,"/change").sum((0,1))
            summary[name].update(retention=ret.tolist(),affected=float(moved[0]/moved[1]),
                                 unaffected=float(moved[2]/moved[3]))
    rng = np.random.default_rng(257162)
    shape = (5000,PER_FAMILY,len(TEST_FAMILIES))
    ids = rng.integers(PER_FAMILY,size=shape)*len(TEST_FAMILIES)+np.arange(len(TEST_FAMILIES))
    gaps = {}
    for name,world in paired.items():
        gap = paired[last]-world
        gaps[name] = [float(gap.mean()),*np.quantile(gap[ids].mean((1,2)),[.025,.975]).tolist()]
    return dict(budgets=BUDGETS,seeds=SEEDS,arms=summary,paired_final_minus=gaps)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    root = p.parse_args().store
    results = summarize(load_file(root/"evaluation.safetensors"))
    dump(root/"report.json",results)
    print("Arm, long-path mean %, by budget %, full coverage by length %, 80% crossing")
    for name,row in results["arms"].items():
        print(name,round(row["mean"]*100,2),[round(x*100,2) for x in row["curve"]],
              [round(x*100,2) for x in row["endpoint"]],row["first_80"])
