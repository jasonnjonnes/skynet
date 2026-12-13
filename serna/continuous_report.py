"""Grade sealed curves without giving any question outcomes back to the learner."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file
import torch

from .continuous_metrics import grade, BUDGETS
from .continuous_run import ARMS
from .continuous_worlds import curriculum, SEEDS, PAIRS
from .learner_metrics import contrast
from .uncapped_study import save


def _read(path):
    return json.loads(path.read_text())


def _grade(scores,truth,active):
    row = grade(scores,truth,active)
    # A constant sign on all 32 final probes is uninformative on balanced
    # tasks. Select the focal output per lane, even when the wiring moves.
    decisions = scores[torch.arange(len(scores)), -1, :, active[:,0]] > 0
    toggle = int(decisions.all(1).sum())
    stay = int((~decisions.any(1)).sum())
    constant = toggle + stay
    return dict(row,constant_count=constant,task_count=len(scores),
                constant_rate=constant/len(scores),always_toggle=toggle,always_stay=stay)


def _average(items):
    def pool(name):
        return sum(row[name]*row["below75_count"] for row in items if row["below75_count"])
    out = {}
    for k in items[0]:
        if k in ("curve","side","exact"):
            out[k] = [mean(a) for a in zip(*(r[k] for r in items),strict=True)]
        elif k in ("below75_count","constant_count","task_count","always_toggle","always_stay"):
            out[k] = sum(t[k] for t in items)
        elif k=="constant_rate":
            out[k] = sum(t["constant_count"] for t in items)/sum(t["task_count"] for t in items)
        elif k.startswith("below75_"):
            n = sum(t["below75_count"] for t in items)
            out[k] = pool(k)/n if n else None
        else:
            out[k] = mean(t[k] for t in items)
    out["arrival"] = out["curve"][0]
    out["final"] = out["curve"][-1]
    return out


def _load(folder,arm,i,plan):
    stem = folder/f"{i}-{arm}"
    info = _read(stem.with_suffix(".json"))
    if ((info["index"],info["arm"],info["width"],info["isolated"])!=
            (i,arm,plan["width"],plan["isolated"]) or
            (info["initial"]==info["final"])!=(arm=="fixed") or len(info["history"])!=18):
        raise RuntimeError("Invalid continuous run")
    for j,r in enumerate(info["history"],1):
        if (r["events"]!=j*5 or r["readings"]!=j*16 or
                (arm!="fixed" and r["adam_step"]!=j)):
            raise ValueError("Continuity failure")
    path = folder/(stem.name+"-scores.safetensors")
    if info["checksum"]!=sha256(path.read_bytes()).hexdigest():
        raise RuntimeError("Changed predictions")
    preds = load_file(path)["scores"]
    if preds.shape!=(18,plan["lanes"],len(BUDGETS),32,12):
        raise ValueError("Missing probes")
    return info["initial"],preds


def _summary(by_seed):
    # Only the six separately trained runs are replicates. Lanes within a
    # run share the same trained writer, and repeated probes are paired.
    out = {}
    for stage in ("source","analog","challenge"):
        runs = [s[stage] for s in by_seed]
        blocks = [_average(list(t)) for t in zip(*runs,strict=True)]
        out[stage] = dict(all=_average(blocks),blocks=blocks,
                          first=_average(blocks[:2]),last=_average(blocks[-2:]))
    return out


def _repeat(rows):
    # In a lane the second occurrence of each analogous device type is
    # exactly three blocks after the first. The wiring and examples are new.
    result = {}
    for name in ("all",*(pair[2] for pair in PAIRS)):
        first = [_average([v for r in run[:3] for k,v in r.items() if k==name or name=="all"])
                 for run in rows]
        later = [_average([v for r in run[3:] for k,v in r.items() if k==name or name=="all"])
                 for run in rows]
        result[name] = dict(first=_average(first),second=_average(later),
            changes={field:contrast([r[field] for r in later],[r[field] for r in first])
                     for field in ("early","lift","arrival","final","learn","reached75")})
    return result


def _diff(runs,left,right,stage):
    result = {}
    for field in ("arrival","early","lift","learn","final","reached75","examples75","constant_rate"):
        def series(arm):
            return [[r[field] for r in seed[stage]] for seed in runs[arm]]
        def gain(values):
            return [mean(row[-2:])-mean(row[:2]) for row in values]
        a = series(left)
        trend = contrast(gain(a),[0.]*len(a))
        if right is None:
            result[field] = trend
            continue
        b = series(right)
        result[field] = dict(
            overall=contrast(list(map(mean,a)),list(map(mean,b))),
            late_minus_early=trend,
            change_vs_control=contrast(gain(a),gain(b)))
    return result


def summarize(folder):
    plan = _read(folder/"plan.json")
    arms = plan["arms"]
    if (plan["parent"]!=_read(folder/"sealed.json")["parent"] or
            arms not in (list(ARMS), ["unlocked"]) or plan["seeds"]!=list(SEEDS)
            or plan["budgets"]!=list(BUDGETS)):
        raise ValueError("Different benchmark design")
    all_rows = {arm:[] for arm in arms}
    analogous = {arm:[] for arm in arms}
    for index in range(len(SEEDS)):
        initial = None
        for arm in arms:
            ident,scores = _load(folder,arm,index,plan)
            initial = initial or ident
            if ident!=initial:
                raise RuntimeError("Unmatched starting state")
            data = curriculum(index,different=arm=="different",lanes=plan["lanes"])
            results = {k:[] for k in ("source","analog","challenge")}
            by_law = []
            for world,logits in zip(data,scores,strict=True):
                r = _grade(logits,world.truth,world.active)
                results[world.stage].append(dict(r,arrival=r["curve"][0],final=r["curve"][-1]))
                if world.stage=="analog":
                    group = {}
                    for _,_,kind in PAIRS:
                        pick = [j for j,t in enumerate(world.laws) if t==kind]
                        group[kind] = _grade(logits[pick],world.truth[pick],world.active[pick])
                    by_law.append(group)
            all_rows[arm].append(results)
            analogous[arm].append(by_law)
    totals = {arm:_summary(runs) for arm,runs in all_rows.items()}
    contrasts, progression = {}, {}
    if arms==["unlocked"]:
        progression["unlocked"] = {stage:_diff(all_rows,"unlocked",None,stage)
                                   for stage in totals["unlocked"]}
    else:
        contrasts = {stage:{arm:_diff(all_rows,"related",arm,stage) for arm in ("different","fixed")}
                     for stage in ("analog","challenge")}
    return dict(plan=plan,mean=totals,contrasts=contrasts,progression=progression,by_run=all_rows,
                analog_repetition={k:_repeat(v) for k,v in analogous.items()})


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    path = cli.parse_args().folder
    torch.set_num_threads(2)
    report = summarize(path)
    save(path/"results.json",report)
    for arm,stages in report["mean"].items():
        for name,d in stages.items():
            print(arm,name,"accuracy by budget",*[round(x*100,2) for x in d["all"]["curve"]])
