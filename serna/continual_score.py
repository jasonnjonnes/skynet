"""Score sealed multi-generation world predictions.

The same held-out worlds are reused at every generation. Average exact
12-bit answers over buttons and queries within a world, then average the
five sampled budgets (4 through 8) equally for learning efficiency. Scores
for 16 passive observations are separate. The intervals resample whole
worlds within families after pairing generations, arms and training seeds.
They are conditional on these seeds and do not treat generations as trials.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .circuit_panels import PAIRS, pack, panels
from .circuit_score import ratio
from .circuit_world import ACTIONS, FAMILIES
from .retention_probe import dump
from .verification_grade import _codes


ARMS = ("loop", "matched")
BUDGETS = (4, 5, 6, 7, 8)
CONTROLS = ("local", "nearest", "lookup")


def _locked(root, plan):
    """Validate every required response before regenerating any exam labels."""
    n, end = plan["worlds"]*len(FAMILIES)*ACTIONS, plan["cycles"]
    seeds = plan["seeds"]
    if (not seeds or len(set(seeds)) != len(seeds) or n < 1 or end < 1
            or plan["offset"] % len(FAMILIES) or sorted(plan["arms"]) != sorted(ARMS)
            or sorted(plan["conditions"]) != ["clean", "drift", "noisy"]
            or tuple(plan["budgets"]) != BUDGETS):
        raise ValueError("Invalid continual trial design")
    cases = {}
    for cycle in range(end+1):
        endpoint = cycle in (0, end)
        conditions = (*plan["conditions"], "passive") if endpoint else ("clean",)
        keys = ["clean/retained"] + [f"{c}/{b}" for c in conditions for b in BUDGETS]
        if endpoint:
            keys.extend(["passive/16", *(f"clean/{name}" for name in CONTROLS)])
        counts = [f"{c}/steps" for c in conditions if c != "passive"]
        for arm in (ARMS if cycle else ("initial",)):
            rows = []
            for seed in seeds:
                row = load_file(root/f"responses-{seed}-{arm}-{cycle}.safetensors", device="cpu")
                for key in keys:
                    _codes(row[key], (n, 2*PAIRS))
                for key in counts:
                    steps = row[key]
                    if (steps.shape != (n,) or steps.dtype != torch.long
                            or not ((steps >= 0) & (steps <= 4)).all()):
                        raise ValueError("Invalid optional observation count")
                rows.append(row)
            cases[cycle, arm] = {k:torch.stack([r[k] for r in rows]) for k in keys+counts}
    return cases


@lru_cache(maxsize=8)
def _resample(worlds):
    """Reuse paired draw counts for every score on a given panel."""
    size = worlds // len(FAMILIES)
    g = torch.Generator().manual_seed(54819)
    # Same draws and interleaved family order as circuit_score.bootstrap.
    draws = torch.randint(size, (10000, size, len(FAMILIES)), generator=g)
    ids = (draws*len(FAMILIES) + torch.arange(len(FAMILIES))).flatten(1)
    return torch.zeros(10000, worlds, dtype=torch.double).scatter_add_(
        1, ids, torch.ones_like(ids, dtype=torch.double))


def _number(x):
    return float(x) if x.isfinite() else None


def _summarize(scores, *, paired=False):
    """Every input is [seed, world]. Missing conditional rates remain missing."""
    data = torch.stack(list(scores.values())).double()
    value = "difference" if paired else "mean"
    result = {name:{} for name in scores}
    draws = _resample(data.size(-1))
    for i, family in enumerate((None, *FAMILIES)):
        selected = slice(i-1, None, len(FAMILIES)) if family else slice(None)
        subset = data[..., selected]
        world = subset.nanmean(1)
        weights = draws[:, selected]
        sampled = (weights @ world.nan_to_num().T) / (weights @ world.isfinite().double().T)
        ci = torch.nanquantile(sampled, sampled.new_tensor([.025, .975]), dim=0)
        for j, name in enumerate(scores):
            report = {value:_number(world[j].nanmean()),
                      "interval":[_number(v) for v in ci[:, j]],
                      "per_seed":[_number(v) for v in subset[j].nanmean(1)]}
            if family:
                result[name].setdefault("families", {})[family] = report
            else:
                result[name].update(report)
    stages = {k:result.pop(k) for k in tuple(result) if k.isdigit()}
    if stages:
        result["stages"] = stages
    return result


def _difference(a, b):
    return {k:a[k]-b[k] for k in a}


def _pairs(hits, challenge):
    correct = hits[..., ::2] & hits[..., 1::2] & challenge
    return ratio(correct.sum((2, 3)), challenge.sum((1, 2)))


def _curve(row, condition, truth, challenge):
    stages = (*BUDGETS, 16) if condition == "passive" else BUDGETS
    rates = {}
    if condition != "passive":
        steps = row[condition+"/steps"].unflatten(1, (len(truth), ACTIONS))
        elective = torch.zeros_like(steps, dtype=torch.double)
    for n in stages:
        hits = row[f"{condition}/{n}"].view(-1, *truth.shape) == truth
        rates[str(n)] = hits.double().mean((2, 3))
        if n in (8, 16):
            rates[f"pairs{n}"] = _pairs(hits, challenge)
        if condition != "passive":
            # Score the prefix that would have been used at the first stop.
            elective += (steps == n-4) * hits.double().mean(3)
    rates["auc"] = torch.stack([rates[str(n)] for n in BUDGETS]).mean(0)
    rates["growth"] = rates["8"] - rates["4"]
    if condition != "passive":
        rates["steps"] = steps.double().mean(2)
        rates["elective"] = elective.mean(2)
    return rates


def _retention(old, new, truth):
    prior, current = (item.view(-1, *truth.shape) == truth for item in (old, new))
    lost = prior & ~current
    gained = current & ~prior
    before, after = (m.double().mean((2, 3)) for m in (prior, current))
    report = _summarize(dict(before=before, after=after,
                              retained=ratio((prior & current).sum((2, 3)), prior.sum((2, 3)))))
    report["change"] = _summarize({"net":after-before}, paired=True)["net"]
    report.update(prior_correct=int(prior.sum()), lost=int(lost.sum()), gained=int(gained.sum()),
                  changed_predictions=int((old != new).sum()))
    return report


def _controls(row, clean, truth, challenge):
    full, gaps = {}, {}
    for name in CONTROLS:
        hits = row["clean/"+name].view(-1, *truth.shape) == truth
        reference = dict(exact=hits.double().mean((2, 3)), pairs=_pairs(hits, challenge))
        full[name] = _summarize(reference)
        gap = _difference(dict(exact=clean["8"], pairs=clean["pairs8"]), reference)
        gaps[name] = _summarize(gap, paired=True)
    return dict(baselines=full, active_minus=gaps)


def _trend(history):
    """Use equal spans from both ends. Slopes describe the observed cycles."""
    end = len(history)-1
    width = end//2
    x = torch.arange(end+1, dtype=torch.double) - end/2
    weights = x / x.square().sum()
    slope = {k:sum(w*r[k] for w,r in zip(weights, history, strict=True)) for k in history[0]}
    report = dict(slope_per_cycle=_summarize(slope, paired=True), span=width)
    if width:
        early = _difference(history[width], history[0])
        late = _difference(history[end], history[end-width])
        for name, delta in (("early", early), ("late", late),
                            ("late_minus_early", _difference(late, early))):
            report[name] = _summarize(delta, paired=True)
    return report


def score(root):
    if not (root/"locked.json").is_file():
        raise RuntimeError("Incomplete continual predictions")
    if (root/"results.json").exists():
        raise FileExistsError(root/"results.json")
    plan = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    records = _locked(root, plan)
    panel = panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True)
    truth = pack(panel.truth).short()
    effects = pack(panel.q).short() ^ truth
    challenge = effects[..., ::2] != effects[..., 1::2]
    start = records[0, "initial"]
    end = plan["cycles"]
    curves, reports = [], []
    for cycle in range(end+1):
        data, summary = {}, {"cycle":cycle}
        conditions = (*plan["conditions"], "passive") if cycle in (0,end) else ("clean",)
        for arm in ARMS:
            row = records[cycle,arm] if cycle else start
            data[arm] = {c:_curve(row, c, truth, challenge) for c in conditions}
            section = {c:_summarize(data[arm][c]) for c in conditions}
            for c in conditions:
                if c != "passive":
                    section[c]["step_counts"] = torch.bincount(row[c+"/steps"].flatten(), minlength=5).tolist()
            section["retention"] = _retention(start["clean/retained"], row["clean/retained"], truth)
            section["active_change"] = _retention(start["clean/8"], row["clean/8"], truth)
            if cycle in (0,end):
                section.update(_controls(row, data[arm]["clean"], truth, challenge))
            summary[arm] = section
        data["loop_minus_matched"] = {c:_difference(data["loop"][c], data["matched"][c]) for c in conditions}
        summary["loop_minus_matched"] = {c:_summarize(v, paired=True)
                                         for c,v in data["loop_minus_matched"].items()}
        reports.append(summary)
        curves.append(data)
        print(cycle, *(round(100*summary[a]["clean"]["auc"]["mean"], 3) for a in ARMS))
    changes, trends = {}, {}
    for arm in (*ARMS, "loop_minus_matched"):
        changes[arm] = {c:_summarize(_difference(v, curves[0][arm][c]), paired=True)
                        for c,v in curves[-1][arm].items()}
        trends[arm] = _trend([g[arm]["clean"] for g in curves])
    report = dict(worlds=len(truth), seeds=plan["seeds"], budgets=plan["budgets"], queries=truth.numel(),
                  eligible_pairs=int(challenge.sum()), worlds_with_pairs=int(challenge.flatten(1).any(1).sum()),
                  cycles=reports, initial_to_final=changes, trends=trends)
    dump(root/"results.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(2)
    score(parser.parse_args().store)
