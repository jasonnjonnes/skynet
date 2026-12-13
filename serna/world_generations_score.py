"""Grade previously locked world predictions, using a world as the sampling unit."""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .circuit_panels import pack, panels
from .circuit_score import bootstrap, summarize
from .retention_probe import dump
from .wide_tables import challenges
from .verification_grade import _codes


def score(root):
    if not (root/"locked.json").exists():
        raise RuntimeError("Incomplete prediction set")
    plan = json.loads((root/"plan.json").read_text())
    seeds = plan["seeds"]
    groups = ("initial",*plan["arms"])
    models = {arm:[load_file(root/f"exam-{s}-{arm}.safetensors") for s in seeds]
              for arm in groups}
    models["direct"] = [load_file(root/f"direct-{s}.safetensors") for s in seeds]
    controls = load_file(root/"controls.safetensors")
    for arm in ("lookup","nearest","local","recent"):
        models[arm] = [{k.replace("/"+arm+"/","/"):t for k,t in controls.items()
                        if "/"+arm+"/" in k}]
    data = panels("cpu", worlds=plan["worlds"],offset=plan["offset"],variable=True)
    x, truth = pack(data.q).short(), pack(data.truth).short()
    other = pack(panels("cpu",worlds=plan["worlds"],offset=plan["inquiry_offset"]).truth).short()

    def read(row, key, target):
        return _codes(row[key],target.flatten(0,1).shape).view_as(target)

    def rates(group, key, target):
        return torch.stack([(read(r,key,target) == target).double().mean((1,2))
                            for r in group])

    report, clean, overall = {}, {}, {}
    for arm, group in models.items():
        grid = torch.stack([torch.stack([rates(group,f"{c}/{n}",truth)
                                         for n in plan["budgets"]])
                            for c in plan["conditions"]])
        pairs = torch.stack([challenges(read(r,"clean/16",truth),x,truth)["pairs"]
                             for r in group]).nanmean(0)
        clean[arm] = grid[0].mean(0)
        overall[arm] = grid.mean((0,1,2))
        report[arm] = dict(primary=summarize(clean[arm].mean(0)),
                           per_seed=clean[arm].mean(1).tolist(),mix=summarize(overall[arm]),
                           clean_pairs16=summarize(pairs),
                           conditions={c:{str(n):summarize(grid[i,j].mean(0))
                                          for j,n in enumerate(plan["budgets"])}
                                       for i,c in enumerate(plan["conditions"])})
        print(arm,"clean",round(100*report[arm]["primary"]["mean"],3),
              "all",round(100*report[arm]["mix"]["mean"],3))

    gaps = {arm:dict(primary=bootstrap((clean["joint"]-clean[arm]).mean(0)),
                     mix=bootstrap(overall["joint"]-overall[arm]))
            for arm in models if arm != "joint"}
    inquiry = {}
    for arm in groups:
        group = models[arm]
        policy = {p:rates(group,"inquiry/"+p,other).mean(0)
                  for p in ("initial","learned","random","uncertainty","elective","matched")}
        steps = torch.stack([row["inquiry/steps"] for row in group])
        if not ((0<=steps) & (steps<=4)).all():
            raise ValueError("Invalid exploration budget")
        inquiry[arm] = dict(scores={p:summarize(rows) for p,rows in policy.items()},
                            extra_steps=float(steps.double().mean()),
                            step_counts=torch.bincount(steps.flatten(),minlength=5).tolist(),
                            learned_minus_random=bootstrap(policy["learned"]-policy["random"]),
                            elective_minus_matched=bootstrap(policy["elective"]-policy["matched"]))
    result = dict(worlds=len(truth),seeds=seeds,arms=report,joint_minus=gaps,inquiry=inquiry)
    dump(root/"results.json",result)
    print("Joint vs matched",gaps["matched"],"Inquiry",inquiry["joint"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store",type=Path,required=True)
    torch.set_num_threads(2)
    score(parser.parse_args().store)
