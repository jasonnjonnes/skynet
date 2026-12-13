"""Read-only paired scoring once all branches and forecasts are sealed."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file

from .learner_baselines import predict
from .learner_exam import check_plan, tag, read, schedule
from .learner_generations import key, MODES
from .learner_metrics import BUDGETS, grade, contrast
from .learner_worlds import NOVEL, PRACTICE, panel
from .uncapped_study import save


def _average(rows):
    out = {}
    for family in rows[0]:
        group = [row[family] for row in rows]
        data = {}
        for field in group[0]:
            if field=="per_world":
                continue
            vals = [r[field] for r in group]
            data[field] = ([mean(v) for v in zip(*vals,strict=True)]
                           if isinstance(vals[0],list) else mean(vals))
        out[family] = data
    return out


def choices(folder,i,width):
    def decisions(mode):
        run = read(folder/f"{i}-{width}-{mode}"/"training.json")
        return [[d for step in g["steps"] for d in step["selected"]] for g in run["history"]]
    result = []
    for a,b in zip(decisions("loop"),decisions("static"),strict=True):
        if any(len(v)!=8 or len(set(v))!=8 or min(v)<0 or max(v)>15 for v in a+b):
            raise RuntimeError("Invalid selected observations")
        result.append(dict(different_sets=sum(set(l)!=set(r) for l,r in zip(a,b,strict=True)),
                           different_order=sum(l!=r for l,r in zip(a,b,strict=True)),total=len(a)))
    return result


def summarize(folder):
    cfg,parent = check_plan(folder)
    exam = folder/"exam"
    lock = read(exam/"sealed.json")
    if lock["parent"]!=parent:
        raise ValueError("Unmatched exam")
    def get(label):
        path = exam/(label+".safetensors")
        if sha256(path.read_bytes()).hexdigest()!=lock["files"][path.name]:
            raise ValueError("Modified exam results")
        return load_file(path)
    rows,integrated,experience,diagnostics = {},{},[],[]
    for i in range(cfg.seeds):
        p = panel(key(cfg,i,"held-out"),cfg.exam_n,exam=True)
        # Only here does the grader use active locations and query outcomes.
        for name,values in predict(p.x,p.y,p.q,BUDGETS).items():
            rows.setdefault(name,[]).append(grade({"scores":values},p))
        rows.setdefault("parent",[]).append(grade(get(f"{i}-parent"),p))
        reference = None
        for width in (0,cfg.width):
            size = "wide" if width else "small"
            experience.append(dict(seed=i,size=size,rounds=choices(folder,i,width)))
            for mode,g,isolated in schedule(cfg):
                raw = get(tag(i,width,mode,g,isolated))
                if mode=="fixed" and isolated:
                    if reference is None:
                        reference = raw
                    peak = max(float((raw[k]-reference[k]).abs().max()) for k in raw)
                    flips = sum(int(((raw[k]>0)!=(reference[k]>0)).sum()) for k in raw)
                    diagnostics.append(dict(seed=i,size=size,generation=g,peak=peak,flips=flips))
                group = rows if isolated else integrated
                group.setdefault(f"{size}.{mode}.{g}",[]).append(grade(raw,p))

    last = cfg.generations
    def paired(group,left,right,family="novel",metric="early"):
        def samples(label):
            return [d[family][metric] for d in group[label]]
        return contrast(samples(left),samples(right))

    comparisons = {}
    for size in ("small","wide"):
        final = f"{size}.loop.{last}"
        start = size+".fixed.0"
        vs = comparisons[size] = {}
        for other in MODES[1:]:
            vs[other] = paired(rows,final,f"{size}.{other}.{last}")
        vs["later_vs_first"] = paired(rows,final,size+".loop.1")
        vs["integrated"] = paired(integrated,final,start)
        vs["familiar"] = paired(rows,final,start,"familiar")
        for field in ("slow","interference","examples75","reached75"):
            vs[field] = paired(rows,final,start,metric=field)
        for family in NOVEL+PRACTICE:
            vs[family] = paired(rows,final,start,family)
        for name in ("sgd","triple","ridge"):
            vs[name] = paired(rows,final,name)
        # Paired slope of early accuracy vs generation in percentage units
        # of 1.0 per generation. No best-of selection or monotonicity filter.
        steps = range(last+1)
        variance = sum((g-last/2)**2 for g in steps)
        slopes = [sum((g-last/2)*rows[f"{size}.loop.{g}" if g else start][i]["novel"]["early"]
                      for g in steps)/variance for i in range(cfg.seeds)]
        vs["slope"] = contrast(slopes,[0.]*len(slopes))
    comparisons["wide_vs_small"] = paired(rows,f"wide.loop.{last}",f"small.loop.{last}")
    return dict(config=vars(cfg),budgets=BUDGETS,primary="novel/early",comparisons=comparisons,
                scores={k:_average(v) for k,v in rows.items()},
                integrated={k:_average(v) for k,v in integrated.items()},checks=diagnostics,
                acquisition=experience,replicates=rows,integrated_replicates=integrated)


def report(folder):
    torch.set_num_threads(2)
    result = summarize(folder)
    save(folder/"results.json",result)
    for label,group in result["scores"].items():
        row = group["novel"]
        print(label,*[round(v*100,3) for v in [row["early"],*row["curve"]]])
    print("Wider minus original",result["comparisons"]["wide_vs_small"])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    report(cli.parse_args().folder)
