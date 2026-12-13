"""Open the relay keys only after the GPU forecasts are sealed."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .relay_exam import twins, ARMS, COUNT
from .relay_score import grade, delta
from .relay_tables import predictions
from .relay_world import panel, SEEDS, LAYOUTS, BUDGETS
from .subconscious import effect


def _linear(x,y,q):
    """Generic ridge on raw public sensors with a bias. No product features."""
    def design(v):
        return torch.cat([v,torch.ones_like(v[:,:,:1])],-1).double()
    a = design(x)
    b = effect(x,y).double()
    return design(q) @ torch.linalg.solve(a.mT @ a + .1*torch.eye(a.size(-1)),a.mT @ b)


def controls(p):
    """Raw evidence is available in full to every table, including after reset."""
    n = len(p.active)
    out = {}
    q = twins(p.queries).flatten(0,1)
    for label in (*LAYOUTS,"empty"):
        if label=="empty":
            sx,sy = p.target_x[:,:0],p.target_y[:,:,:0]
        else:
            sx,sy = p.source[label]
        for stop in BUDGETS:
            x = twins(torch.cat((sx,p.target_x[:,:stop]),1)).flatten(0,1)
            y = torch.cat((sy,p.target_y[:,:,:stop]),2).flatten(0,1)
            items = predictions(x,y,q)
            items["linear"] = _linear(x,y,q)
            for name,scores in items.items():
                out.setdefault(name,{})[label+"."+str(stop)] = scores.unflatten(0,(n,2))
    return out


def summarize(folder):
    plan = json.loads((folder/"plan.json").read_text())
    complete = json.loads((folder/"complete.json").read_text())
    if (plan["parent"]!=complete["parent"] or plan["seeds"]!=list(SEEDS)
            or plan["count"]!=COUNT or plan["arms"]!=list(ARMS)
            or plan["budgets"]!=list(BUDGETS) or plan["primary"]!="new_inlets.4"):
        raise ValueError("Unexpected experimental plan")
    panels = [panel(seed,COUNT) for seed in SEEDS]
    forecasts = {a:[load_file(folder/f"{a}-{s}.safetensors") for s in SEEDS] for a in ARMS}
    for p in panels:
        for name,rows in controls(p).items():
            forecasts.setdefault(name,[]).append(rows)
    truth = torch.cat([p.truth for p in panels])
    active = torch.cat([p.active for p in panels])
    result = {}
    diagnostics = {}
    for name,blocks in forecasts.items():
        scores = {k:torch.cat([row[k] for row in blocks]) for k in blocks[0]}
        result[name] = {k:grade(v,truth,active) for k,v in scores.items()}
        if name in ARMS:
            # Swapping only the carried matrix must agree with the opposite
            # variant until target observations become informative.
            checks = []
            for step in ("local","0","1","2","4","8"):
                empty = scores["empty."+step]
                checks.append((empty,empty.flip(1)))
                for layout in LAYOUTS:
                    checks.append((scores[layout+"."+step],
                                   scores[layout+"_swap."+step].flip(1)))
            diagnostics[name] = dict(
                duplicate_flips=sum(int(((a>0)!=(b>0)).sum()) for a,b in checks),
                max_abs=max(float((a-b).abs().max()) for a,b in checks),
                zero_peak=max(float((scores[k+".0"]-scores["empty.0"]).abs().max())
                              for k in LAYOUTS))
    key = plan["primary"]
    gain = {}
    for name in ARMS:
        group = result[name]
        gain[name] = {other:delta(group[key],group[other])
                      for other in ("new_inlets_swap.4","empty.4")}
    for ref in ("parent","base","connected_isolated","local","triple","linear","nearest"):
        gain["connected_vs_"+ref] = delta(result["connected"][key],result[ref][key])
    gain["isolated_gap"] = delta(result["connected_isolated"][key],result["base_isolated"][key])
    return dict(worlds=len(active),scores=result,diagnostics=diagnostics,gain=gain)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    report = summarize(args.folder)
    with (args.folder/"summary.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for name,score in report["scores"].items():
        print(name,*(round(score[k+".4"]["primary"]*100,2) for k in LAYOUTS))


if __name__=="__main__":
    main()
