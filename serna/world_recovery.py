"""Retrospective recovery analysis on locked world predictions. No model runs."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from .circuit_panels import pack, panels
from .circuit_world import BITS, FAMILIES
from .retention_probe import dump
from .verification_grade import _codes
from .wide_world_score import _locked


def _distribution(samples):
    if not samples:
        return None
    return dict(zip(("median", "p90", "p95", "maximum"),
                    np.percentile(samples, [50, 90, 95, 100]).tolist()))


def dip(hits, total, *, running_peak=False):
    """Measure the largest drawdown. Ties use the earliest trough.

    Depth uses net accuracy. Time starts with the first below-reference
    sample of that episode. Other losses after recovery are counted separately.
    """
    counts = np.asarray(hits)
    if (total < 1 or counts.ndim != 1 or len(counts) < 2
            or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0) or np.any(counts > total)):
        raise ValueError("Invalid exact counts")
    counts = counts.astype(np.int64)
    ref = np.maximum.accumulate(counts) if running_peak else counts[0]
    loss = ref - counts
    trough = int(loss.argmax())
    if not loss[trough]:
        return None
    previous = int(np.flatnonzero(loss[:trough] <= 0)[-1])
    threshold = int(counts[trough] + loss[trough])
    recoveries = np.flatnonzero(counts[trough+1:] >= threshold)
    back = int(trough + 1 + recoveries[0]) if recoveries.size else None
    return dict(reference_correct=threshold, first_below=previous+1,
                trough=trough, trough_correct=int(counts[trough]),
                depth_pp=100*int(loss[trough])/total, first_return=back,
                cycles_below=(back or len(counts))-previous-1,
                at_reference_by_end=bool(counts[-1] >= threshold))


def _drawdowns(rows, total, labels, *, peak=False):
    cases = [(result, label, counts) for counts, label in zip(rows, labels, strict=True)
             if (result := dip(counts, total, running_peak=peak)) is not None]
    closed = [r for r, _, _ in cases if r["first_return"] is not None]
    unclosed = [r for r, _, _ in cases if r["first_return"] is None]

    def worst(items):
        if items:
            r, label, counts = max(items, key=lambda item: item[0]["depth_pp"])
            return dict(**label, **r, correct=counts.tolist())
        return None

    return dict(n=len(rows), dipped=len(cases), returned=len(closed),
                no_return_observed=len(unclosed),
                returned_then_below_at_end=sum(not r["at_reference_by_end"] for r in closed),
                below_at_end=sum(not r["at_reference_by_end"] for r, _, _ in cases),
                depth_pp=_distribution([r["depth_pp"] for r, _, _ in cases]),
                returned_depth_pp=_distribution([r["depth_pp"] for r in closed]),
                returned_cycles_below=_distribution([r["cycles_below"] for r in closed]),
                open_depth_pp=_distribution([r["depth_pp"] for r in unclosed]),
                worst=worst(cases), worst_returned=worst([c for c in cases if c[0]["first_return"] is not None]),
                worst_returned_and_held=worst([c for c in cases if c[0]["at_reference_by_end"]]))


def wrong_bits(hits, worst):
    """Largest count of incorrect devices per previously correct query."""
    if worst.shape != hits.shape[1:] or np.any(worst > BITS):
        raise ValueError("Expected one maximum Hamming distance per prediction")
    failed = hits[0] & (worst > 0)
    def distribution(rows):
        h = np.bincount(worst[rows])
        return {str(i):int(v) for i, v in enumerate(h) if v}
    return dict(ever_lost=distribution(failed),
                correct_at_end_after_loss=distribution(failed & hits[-1]),
                lost_at_end=distribution(failed & ~hits[-1]))


def answers(hits):
    """One binary trajectory per prediction, pooling all non-time dimensions."""
    if hits.dtype != np.bool_ or hits.ndim < 2 or not hits.size or len(hits) < 2:
        raise ValueError("Expected binary trajectories with a baseline")
    old = hits[0]
    lost = old & ~hits[1:].all(0)
    # Include cycle-0 successes only. A single later correct prediction
    # counts as a return even if the answer subsequently regresses again.
    failed = np.zeros_like(old)
    first = np.zeros_like(old, dtype=np.int32)
    recovered = np.zeros_like(old)
    times = np.zeros(len(hits), dtype=np.int64)
    per_cycle = []
    for i, row in enumerate(hits[1:], 1):
        new = old & ~failed & ~row
        first[new] = i
        failed |= new
        back = failed & ~recovered & row
        recovered |= back
        times += np.bincount(i-first[back], minlength=len(hits))
        per_cycle.append(dict(cycle=i, new_lapses=int(new.sum()), first_returns=int(back.sum()),
                              original_lost=int((old & ~row).sum()), gained=int((~old & row).sum())))
    return dict(initial=int(old.sum()), ever_lost=int(lost.sum()), ever_returned=int(recovered.sum()),
                never_returned=int((lost & ~recovered).sum()),
                correct_at_end_after_loss=int((lost & hits[-1]).sum()),
                returned_then_lost_at_end=int((recovered & ~hits[-1]).sum()),
                correct_last_three_after_loss=int((lost & hits[-3:].all(0)).sum()) if len(hits) >= 4 else None,
                cycles_to_first_return={str(i):int(v) for i, v in enumerate(times) if v},
                per_cycle=per_cycle)


def windows(hits):
    """Compare adjacent windows with identical time to observe recovery.

    Overlapping samples and repeat losses are allowed. Denominators count
    answer opportunities, not independent worlds or unique answers.
    """
    width = (len(hits)-1)//2
    if width < 3:
        return {}
    result = {}
    for name, start in (("early", 0), ("late", len(hits)-1-width)):
        eligible = wrong = back = held = 0
        for i in range(start+1, start+width-1):
            previous = hits[i-1]
            down = previous & ~hits[i]
            eligible += int(previous.sum())
            wrong += int(down.sum())
            back += int((down & (hits[i+1] | hits[i+2])).sum())
            held += int((down & hits[i+1] & hits[i+2]).sum())
        result[name] = dict(loss_cycles=[start+1, start+width-2], eligible=eligible, losses=wrong,
                            loss_rate=wrong/eligible if eligible else None, returns_in_two=back,
                            return_rate=back/wrong if wrong else None,
                            correct_on_both=held, both_rate=held/wrong if wrong else None)
    return result


def summarize(hits, labels):
    # [cycle, world x seed x condition, button x question]
    _, tasks, examples = hits.shape
    counts = hits.sum(-1).T
    together = counts.sum(0)
    return dict(accuracy_pct=(100*together/(tasks*examples)).tolist(),
                panel_dip=dip(together, tasks*examples),
                panel_peak_dip=dip(together, tasks*examples, running_peak=True),
                per_task_from_baseline=_drawdowns(counts, examples, labels),
                per_task_from_peak=_drawdowns(counts, examples, labels, peak=True),
                answers=answers(hits), windows=windows(hits))


def describe(hits, labels):
    results = dict(overall=summarize(hits, labels))
    for name in ("family", "condition", "seed"):
        results[name] = {}
        for val in dict.fromkeys(label[name] for label in labels):
            ids = [i for i, label in enumerate(labels) if label[name] == val]
            results[name][str(val)] = summarize(hits[:, ids], [labels[i] for i in ids])
    return results


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    if not (root/"locked.json").exists():
        raise ValueError("Missing lock for prediction files")
    plan = json.loads((root/"plan.json").read_text())
    paths = _locked(root, plan)
    tags = [(c, s) for c in plan["conditions"] for s in plan["seeds"]]
    for i in range(1, len(paths)):
        with safe_open(root/f"audit-{i}.safetensors", framework="pt", device="cpu") as f:
            if not all(f"{c}/{s}/retained" in f.keys() for c, s in tags):
                raise ValueError("Missing original skill prediction")
    truth = pack(panels("cpu", worlds=plan["worlds"], offset=plan["offset"], variable=True).truth).short()
    worlds, actions, queries = truth.shape
    labels = [dict(condition=c, seed=s, world=plan["offset"]+j, family=FAMILIES[j % len(FAMILIES)])
              for c, s in tags for j in range(worlds)]
    budget = plan["budgets"][-1]
    report = dict(source=str(root), worlds=worlds, queries_per_world=actions*queries,
                  cycles=plan["cycles"], observations_per_button=budget)
    distances = {}
    bits = np.array([i.bit_count() for i in range(1 << BITS)], dtype=np.uint8)
    history = np.empty((len(paths), len(labels), actions*queries), dtype=np.bool_)
    for mode in ("stored", "wide", "restricted"):
        worst = np.zeros(history.shape[1:], dtype=np.uint8)
        for i, path in enumerate(paths):
            key = f"{mode}/{budget}"
            if mode == "stored":
                if i:
                    path, key = root/f"audit-{i}.safetensors", "retained"
                else:
                    key = "restricted/slow"
            with safe_open(path, framework="pt", device="cpu") as f:
                for index, (c, s) in enumerate(tags):
                    pred = f.get_tensor(f"{c}/{s}/{key}")
                    codes = _codes(pred, (worlds*actions, queries)).view_as(truth)
                    errors = bits[(codes ^ truth).flatten(1).numpy()]
                    rows = slice(index * worlds, (index+1) * worlds)
                    history[i, rows] = errors == 0
                    np.maximum(worst[rows], errors, out=worst[rows])
        report[mode] = describe(history, labels)
        distances[mode] = wrong_bits(history, worst)
        stats = report[mode]["overall"]
        group = stats["per_task_from_baseline"]
        print(mode, "dipped, returned, open", group["dipped"], group["returned"],
              group["no_return_observed"], "returned depth in points", group["returned_depth_pp"],
              "duration in cycles", group["returned_cycles_below"], flush=True)
    output.mkdir(parents=True, exist_ok=False)
    dump(output/"recovery.json", report)
    dump(output/"bit-depth.json", distances)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.source, args.store)
