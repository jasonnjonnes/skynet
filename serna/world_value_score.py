"""Grade locked exploration decisions and all hypothetical first moves on CPU."""
import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .circuit_panels import PAIRS, pack, panels
from .circuit_score import bootstrap, ratio, summarize
from .circuit_world import ACTIONS, FAMILIES
from .retention_probe import dump
from .verification_grade import _codes


OPTIONS = 16
COST = .001


def _locked(root, plan):
    """Check all seeds and decision shapes before generating any test answers."""
    arms, seeds, conditions = plan["arms"], plan["seeds"], plan["conditions"]
    if (any(not group or len(set(group)) != len(group) for group in (arms, seeds, conditions))
            or plan["worlds"] < 1 or plan["offset"] % len(FAMILIES) or "clean" not in conditions
            or not {"ranked", "original", "random", "uncertainty", "matched", "elective"} <= set(arms)):
        raise ValueError("Invalid policy plan")
    methods = [m for m in ("ranked", "pointwise", "original", "uncertainty") if m in arms]
    n, q = plan["worlds"]*len(FAMILIES)*ACTIONS, 2*PAIRS
    rows = []
    for seed in seeds:
        row = load_file(root/f"test-{seed}.safetensors", device="cpu")
        for c in conditions:
            for key in (*arms, "retention_before", "retention_after"):
                _codes(row[f"{c}/{key}"], (n, q))
            steps = row[f"{c}/steps"]
            if steps.shape != (n,) or steps.dtype != torch.long or not ((0 <= steps) & (steps <= 4)).all():
                raise ValueError("Invalid inquiry counts")
        _codes(row["audit/before"], (n, q))
        _codes(row["audit/predictions"], (n, OPTIONS, q))
        for method in methods:
            values = row[f"audit/{method}"]
            if (values.shape != (n, OPTIONS) or not values.is_floating_point()
                    or not values.isfinite().all()):
                raise ValueError("Invalid predicted first-move values")
        rows.append(row)
    return rows, methods


def _summary(rates):
    """One value per seed and world. Summarize across seeds before worlds."""
    return dict(**summarize(rates.nanmean(0)),
                per_seed=[float(v.nanmean()) if v.isfinite().any() else None for v in rates])


def _paired(a, b):
    gap = a - b
    return dict(**bootstrap(gap.mean(0)), per_seed=gap.mean(1).tolist())


def _condition(rows, arms, c, truth, challenge):
    def correct(key):
        return torch.stack([r[f"{c}/{key}"].view_as(truth) == truth for r in rows])

    # The challenge requires both members of each neighboring pair to be
    # correct, and only counts pairs where the true effect changes.
    eligible = challenge.sum((1, 2))
    result, rates = {}, {}
    if c == "clean":
        base = torch.stack([row["audit/before"].view_as(truth) == truth for row in rows])
    for arm in arms:
        hits = correct(arm)
        rates[arm] = hits.double().mean((2, 3))
        both = hits[..., ::2] & hits[..., 1::2] & challenge
        result[arm] = dict(exact=_summary(rates[arm]),
                           pairs=_summary(ratio(both.sum((2, 3)), eligible)))
        if c == "clean":
            prior = int(base.sum())
            lost = int((base & ~hits).sum())
            result[arm]["active_change"] = dict(prior_correct=prior,lost=lost,
                gained=int((~base & hits).sum()),retained=1-lost/prior if prior else None)
    before, after = correct("retention_before"), correct("retention_after")
    changed = sum(int((r[f"{c}/retention_before"] != r[f"{c}/retention_after"]).sum())
                  for r in rows)
    old, new = before.double().mean((2, 3)), after.double().mean((2, 3))
    retained = ratio((before & after).sum((2, 3)), before.sum((2, 3)))
    retention = dict(before=_summary(old), after=_summary(new), after_minus_before=_paired(new, old),
                     retained=_summary(retained), originally_correct=int(before.sum()),
                     lost=int((before & ~after).sum()), gained=int((~before & after).sum()),
                     changed_predictions=changed, identical=(changed == 0))
    steps = torch.stack([r[f"{c}/steps"].view(len(truth), ACTIONS) for r in rows])
    return dict(arms=result, retention=retention,
                extra_steps=_summary(steps.double().mean(2)),
                step_counts=torch.bincount(steps.flatten(), minlength=5).tolist(),
                ranked_minus={m:_paired(rates["ranked"], v) for m,v in rates.items() if m != "ranked"},
                elective_minus_matched=_paired(rates["elective"], rates["matched"]))


def concordance(predicted, realized):
    """Equal weight per decision row. Omit tied realizations, split predicted ties."""
    i, j = torch.triu_indices(realized.size(-1), realized.size(-1), offset=1)
    actual = (realized[..., i] - realized[..., j]).sign()
    predicted = (predicted[..., i] - predicted[..., j]).sign()
    ordered = actual != 0
    credit = (1 + actual * predicted) * .5
    return ratio((credit * ordered).sum(-1), ordered.sum(-1))


def _calibration(predicted, gain, method):
    # No log probabilities are recoverable from packed state predictions.
    # For the original log-score head show observed accuracy by predicted
    # range, but never subtract an accuracy from a predicted log score.
    observed = gain - COST
    exact = method != "original"
    report = dict(prediction_units="net_exact_gain" if exact else "net_log_score_gain",
                  predicted=float(predicted.mean()), realized_net_exact=float(observed.mean()),
                  bins=[])
    boundaries = predicted.new_tensor([-.02, -.005, 0., .005, .02])
    index = torch.bucketize(predicted.contiguous(), boundaries)
    for i in range(len(boundaries)+1):
        selected = index == i
        if selected.any():
            values = predicted[selected]
            report["bins"].append(dict(count=len(values), minimum=float(values.min()),
                                       maximum=float(values.max()), predicted=float(values.mean()),
                                       realized_net_exact=float(observed[selected].mean())))
    if exact:
        error = predicted - observed
        report.update(bias=float(error.mean()), mae=float(error.abs().mean()),
                      rmse=float(error.square().mean().sqrt()))
    return report


def _audit(rows, methods, truth):
    """Grade each of sixteen choices on the same questions as the initial state."""
    def read(name):
        return torch.stack([r["audit/"+name] for r in rows]).unflatten(1, (len(truth), ACTIONS))

    base = (read("before") == truth).sum(-1)
    hits = (read("predictions") == truth.unsqueeze(-2)).sum(-1)
    gain = (hits - base[..., None]).double() / truth.size(-1)
    top, expected = gain.amax(3), gain.mean(3)
    gains = {"oracle":top.mean(2), "random":expected.mean(2)}
    results = {}
    for method in methods:
        scores = read(method).double()
        index = scores.argmax(3, keepdim=True)
        chosen = gain.gather(3, index).squeeze(3)
        gains[method] = chosen.mean(2)
        ordered = concordance(scores, hits)
        row = dict(gain=_summary(gains[method]), concordance=_summary(ordered.nanmean(2)),
                   rows_with_order=int(ordered.isfinite().sum()),
                   top_hit_rate=_summary((chosen == top).double().mean(2)),
                   regret=_summary((top-chosen).mean(2)),
                   minus_random=_paired(gains[method], gains["random"]))
        if method != "uncertainty":
            row["calibration"] = _calibration(scores, gain, method)
            row["selected_calibration"] = _calibration(scores.gather(3, index).squeeze(3), chosen, method)
        results[method] = row
    return dict(rows=base.numel(), cost=COST, initial=_summary(base.double().mean(2)/truth.size(-1)),
                oracle_gain=_summary(gains["oracle"]), random_gain=_summary(gains["random"]),
                methods=results, ranked_minus={m:_paired(gains["ranked"], v)
                                               for m,v in gains.items() if m != "ranked"})


def score(root):
    if not (root/"locked.json").is_file():
        raise RuntimeError("Lock all decisions before grading")
    if (root/"results.json").exists():
        raise FileExistsError(root/"results.json")
    plan = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    rows, methods = _locked(root, plan)
    data = panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True)
    truth = pack(data.truth).short()
    effects = pack(data.q).short() ^ truth
    challenge = effects[..., ::2] != effects[..., 1::2]
    report = dict(worlds=len(truth), seeds=plan["seeds"], queries=truth.numel(),
                  eligible_pairs=int(challenge.sum()), worlds_with_pairs=int(challenge.flatten(1).any(1).sum()),
                  conditions={c:_condition(rows, plan["arms"], c, truth, challenge)
                              for c in plan["conditions"]},
                  audit=_audit(rows, methods, truth))
    dump(root/"results.json", report)
    for c, result in report["conditions"].items():
        print(c, {arm:round(100*v["exact"]["mean"], 3) for arm,v in result["arms"].items()})
        print("Changed stored predictions", result["retention"]["changed_predictions"])
    print("Clean paired gain over original", report["conditions"]["clean"]["ranked_minus"]["original"])
    print("First-move concordance", {m:v["concordance"]["mean"] for m,v in report["audit"]["methods"].items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    torch.set_num_threads(2)
    score(parser.parse_args().store)
