"""Exploratory control for throwing away old observations after a rule change."""
import argparse
from pathlib import Path

import torch

from .circuit_baselines import fit, predict
from .circuit_exam import learner_snapshots, local_table
from .circuit_panels import panels, pack
from .circuit_score import bootstrap, summarize
from .retention_probe import dump
from .subconscious_sleep import SEEDS, writer


@torch.inference_mode()
def run(root, device):
    results = {}
    for name, group in (("fixed", panels(device)), ("new", panels(device, offset=300, variable=True))):
        x = group.x.flatten(0,1)[:,:16]
        query = group.q.flatten(0,1)
        for kind in ("y","drift"):
            y = getattr(group,kind).flatten(0,1)[:,:16]
            predictions = {}
            for n in (16,8):
                a,b = x[:,-n:],y[:,-n:]
                predictions[f"local-{n}"] = predict(local_table(a,b),query)
                predictions[f"rules-{n}"] = fit("rules",a,b)(query)
            for seed in SEEDS:
                model = writer(root,seed,1000,device)
                fast,slow = learner_snapshots(model,x,y,(16,))[16]
                predictions[f"fast-{seed}"] = predict(fast,query)
                predictions[f"slow-{seed}"] = predict(slow,query)
            gold = pack(group.truth)
            scores = {k:(pack(v).view_as(gold)==gold).double().mean((1,2)).cpu()
                      for k,v in predictions.items()}
            for tag in ("fast","slow"):
                scores[tag] = torch.stack([scores[f"{tag}-{s}"] for s in SEEDS]).mean(0)
            results[name+"-"+kind] = {k:summarize(v) for k,v in scores.items()}
            results[name+"-"+kind]["fast_minus_recent_rules"] = bootstrap(scores["fast"]-scores["rules-8"])
            print(name,kind, {k:round(100*float(v.mean()),2) for k,v in scores.items()},flush=True)
    dump(root/"recency.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    run(args.store,args.device)
