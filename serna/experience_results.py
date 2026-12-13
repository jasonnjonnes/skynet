"""Pool the frozen language trial's JSON results without loading a model."""
import json
from pathlib import Path
from statistics import fmean


def _task(trials, exams, kind):
    # Exam rows follow the assignment's insertion order, not feedback order.
    changes, probability = [], []
    recovered = lost = open_correct = before = after = 0
    for trial, exam in zip(trials, exams, strict=True):
        gold = trial["assignment"].values()
        base, now = trial["curve"][0][kind], exam[kind]
        before += len(gold) * base["nll"]
        after += len(gold) * now["nll"]
        open_correct += now["open_correct"]
        for y, a, b, p, q in zip(gold, base["guesses"], now["guesses"],
                                  base["probability"], now["probability"], strict=True):
            probability.append(q)
            if a != y:
                changes.append(q - p)
                recovered += b == y
            elif b != y:
                lost += 1
    n = len(probability)
    correct = n - len(changes) + recovered - lost
    if correct != sum(e[kind]["correct"] for e in exams):
        raise ValueError("Exam counts disagree with the ordered assignments")
    return dict(correct=correct, accuracy=correct/n, open_correct=open_correct,
                open_accuracy=open_correct/n, probability=fmean(probability), nll=after/n,
                nll_gain=(before-after)/n, initially_missed=len(changes), recovered=recovered,
                lost=lost, missed_probability_gain=fmean(changes) if changes else None)


def _stage(trials, exams):
    result = {kind: _task(trials, exams, kind) for kind in ("recall", "reword", "application")}
    guards = [pair for trial, exam in zip(trials, exams, strict=True)
              for pair in zip(trial["curve"][0]["retained"], exam["retained"], strict=True)]
    known = sum(a for a, _ in guards)
    kept = sum(a and b for a, b in guards)
    result["retention"] = dict(n=len(guards), correct=sum(b for _, b in guards),
                               initially_correct=known, retained=kept, lost=known-kept,
                               fraction=kept/known if known else None)
    return result


def summarize(store):
    """Read planned arms only. Brier scores use the forecasts made before grading.

    All rates are fractions. Counts pool seed-item pairs, including repeated
    guard prompts across seeds. Gains and recoveries always use that task's
    pre-lesson baseline, even for the isolated slow-weight restart.
    """
    def read(name):
        return json.loads((Path(store)/(name+".json")).read_text(encoding="utf-8"))

    plan = read("plan")
    modes, assignments = {}, {}
    for mode in plan["modes"]:
        trials = []
        for seed in plan["seeds"]:
            trial = read(f"{seed}-{mode}")
            rows = list(trial["assignment"].items())
            if (trial["seed"] != seed or trial["arm"] != mode or len(trial["curve"]) != 3
                    or assignments.setdefault(seed, rows) != rows):
                raise ValueError("Mismatched trial or incomplete learning curve")
            trials.append(trial)
        attempts = [a for t in trials for a in t["attempts"]]
        result = dict(examples=sum(len(t["assignment"]) for t in trials), attempts=len(attempts),
                      raw_brier=fmean((a["correct"]-a["raw"])**2 for a in attempts),
                      monitor_brier=fmean((a["correct"]-a["confidence"])**2 for a in attempts),
                      writes=sum(a["used"] for a in attempts),
                      isolated_windows=sum(w["isolated"] for t in trials for w in t["windows"]))
        for i, name in enumerate(("baseline", "after_first", "after_second")):
            result[name] = _stage(trials, [t["curve"][i] for t in trials])
        result["restart"] = _stage(trials, [t["restart"] for t in trials])
        modes[mode] = result
    return dict(seeds=plan["seeds"], modes=modes)
