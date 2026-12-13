"""Private scoring after forecasts and sensor choices are sealed.

One seed is one replicate. A paired reminder appears twice with the same
choice, so neither reminder copies nor individual probes are replicates.
"""
import torch

from .recall_lessons import lessons


BUDGETS = (0, 1, 2, 4, 8, 16)
MODES = ("none", "partial", "chosen", "random", "full", "shared")
STOP = 12


def _check(record, size):
    prefix = (size, 6, 6)
    for field, extra in (("curve", (len(BUDGETS),)), ("recall", (len(MODES),)), ("replay", ())):
        x = record[field]
        if (x.device.type != "cpu" or x.shape != (*prefix, *extra, 32, 12)
                or not x.is_floating_point() or not x.isfinite().all()):
            raise ValueError(f"Invalid {field} forecasts")
    for field in ("actions", "random", "shared"):
        x = record[field]
        if (x.device.type != "cpu" or x.shape != prefix
                or x.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
                or not ((0 <= x) & (x <= STOP)).all()):
            raise ValueError(f"Invalid {field} choices")
        if not torch.equal(x[:, :3], x[:, 3:]):
            raise ValueError(f"Different {field} for identical partial reminders")
    if not torch.equal(record["actions"] == STOP, record["random"] == STOP):
        raise ValueError("Random control used a different observation budget")


def _metrics(record, truth, active, diagnostic, hidden):
    # All twelve forecasts were made blind. Only the grader picks the focal
    # output. Nine channels always predict persistence, inflating bit averages.
    def score(logits):
        correct = (logits > 0) == (truth[:, :, :, None] > 0)
        columns = active[..., None, None, :1].expand(*correct.shape[:-1], 1)
        focal = correct.gather(-1, columns).squeeze(-1)
        return focal.double().mean((2, 4)), correct.all(-1).double().mean((2, 4))

    curve = score(record["curve"])
    recall = score(record["recall"])
    replay = score(record["replay"].unsqueeze(3))
    result = {}
    for i, prefix in enumerate(("", "exact_")):
        line = curve[i].mean(1)
        for j, n in enumerate(BUDGETS):
            result[f"{prefix}curve_{n}"] = line[:, j]
        result[prefix + "early"] = line[:, 1:-1].mean(1)
        result[prefix + "final"] = line[:, -1]
        result[prefix + "lift"] = line[:, -1] - line[:, 0]
        for j, name in enumerate(MODES):
            result[prefix + "recall_" + name] = recall[i][:, :, j].mean(1)
        result[prefix + "replay"] = replay[i][:, :, 0].mean(1)
    # Every A lesson has at least three intervening lessons before recall.
    for j, name in enumerate(MODES):
        result["older_recall_" + name] = recall[0][:, :3, j].mean(1)
    result["older_replay"] = replay[0][:, :3, 0].mean(1)

    def rate(x):
        return x.double().mean((1, 2))

    for field, prefix in (("actions", ""), ("random", "random_"), ("shared", "shared_")):
        choice = record[field]
        seek = choice != STOP
        missing = hidden.gather(-1, choice.long().clamp_max(STOP-1)[..., None]).squeeze(-1)
        if (seek & ~missing).any():
            raise ValueError(f"Already visible sensor requested in {field}")
        result[prefix + "seek"] = rate(seek)
        result[prefix + "stop"] = rate(~seek)
        result[prefix + "diagnostic"] = rate(choice == diagnostic)
    return result


def _summary(values):
    return dict(mean=float(values.mean()), by_seed=values.tolist())


def _paired(left, right):
    delta = left - right
    wins, losses = int((delta > 1.e-12).sum()), int((delta < -1.e-12).sum())
    return dict(**_summary(delta), wins=wins, ties=len(delta)-wins-losses, losses=losses)


def rule_scores(logits, worlds):
    """Recover the rule family from private truth only after forecasts are sealed."""
    from itertools import combinations, product
    from .subconscious import features
    idx = torch.tensor(list(combinations(range(12), 3)))
    signs = torch.tensor(list(product((-1., 1.), repeat=3)))
    families, correct = [], []
    for w, outputs in zip(worlds, logits, strict=True):
        col = w.active[:, None, :1].expand(-1, w.q.size(1), 1)
        expected = w.truth.gather(-1, col)
        # Some rules agree accidentally on all 32 exam inputs. Identify the
        # family using all 48 labeled cases, then grade just the private 32.
        states = torch.cat([w.x, w.q], 1)
        study = (-w.x*w.y).gather(-1, col[:, :w.x.size(1)])
        labels = torch.cat([study, expected], 1)
        basis = features(states)[..., 1:]
        match = ((basis * labels).sum(1).abs() == states.size(1))
        votes = (states[:, :, idx] @ signs.T).sign()
        fits = torch.stack((match[:, :12].any(1), match[:, 12:].any(1),
                            (votes == labels[..., None]).all(1).any((1,2))), -1)
        if not (fits.sum(1) == 1).all():
            raise ValueError("Ambiguous family in private probes")
        families.append(fits)
        pred = outputs.gather(-1, col[:, None].expand(*outputs.shape[:-1], 1))
        correct.append(((pred > 0) == (expected[:, None] > 0)).double().mean((2,3)))
    rows = torch.cat(correct)
    return {name: rows[mask].mean(0) for name, mask in
            zip(("copy", "product", "majority"), torch.cat(families).T, strict=True)}


@torch.no_grad()
def summarize(data: dict, seeds: tuple):
    """Return fractions in seed order, with natural minus backprop contrasts."""
    if not data or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Need at least one arm and independent seed values")
    start = None
    for record in data.values():
        _check(record, len(seeds))
        # Different experience on preceding lessons can change the prior.
        initial = record["curve"][:, 0, :, 0]
        if start is not None and not torch.equal(start, initial):
            raise ValueError("First-lesson starting logits differ across arms")
        start = initial
    worlds = [lessons(seed) for seed in seeds]

    def private(field):
        return torch.stack([torch.stack([getattr(w, field) for w in run]) for run in worlds])

    truth, active = private("truth"), private("active")
    diagnostic, hidden = private("diagnostic"), private("hidden")
    if (truth.gather(-1, active[..., None, :1].expand(*truth.shape[:-1], 1)).sum(-2) != 0).any():
        raise ValueError("Unbalanced focal probes")
    scores = {name: _metrics(record, truth, active, diagnostic, hidden)
              for name, record in data.items()}
    arms = {name: {k: _summary(v) for k, v in row.items()} for name, row in scores.items()}
    paired, within = {}, {}
    for name, row in scores.items():
        within[name] = {a + "_vs_" + b: _paired(row["recall_" + a], row["recall_" + b])
                        for a, b in (("chosen", "random"), ("chosen", "partial"),
                                     ("partial", "none"), ("full", "partial"),
                                     ("shared", "random"))}
        within[name]["diagnostic_vs_random"] = _paired(row["diagnostic"], row["random_diagnostic"])
        within[name]["replay_vs_partial"] = _paired(row["replay"], row["recall_partial"])
    for setting, suffix in (("plain", ""), ("fit", "_fit")):
        nat, grad = "natural" + suffix, "backprop" + suffix
        if nat not in data or grad not in data:
            continue
        for arm in (nat, grad):
            if not torch.equal(data[arm]["shared"], data[nat]["actions"]):
                raise ValueError("Shared observations differ from natural actions")
        paired[setting] = {k: _paired(v, scores[grad][k]) for k, v in scores[nat].items()}
    return dict(seeds=list(seeds), arms=arms, paired=paired, within=within)


def breakdown(folder):
    """Independent, read-only analysis on a completed original or random run."""
    import json
    from hashlib import sha256
    from safetensors.torch import load_file
    from .lesson_baseline import correlation
    plan = json.loads((folder / "plan.json").read_text())
    sealed = json.loads((folder / "sealed.json").read_text())["files"]
    random = "seeds" in plan
    seeds = plan["seeds" if random else "exam"]
    arms = plan["rates"] if random else plan["arms"]
    scores = {}
    for index, seed in enumerate(seeds):
        worlds = lessons(seed, unstructured=random)
        curves = dict(correlation=torch.stack([correlation(w) for w in worlds]))
        for name in arms:
            path = folder / f"{index}-{name}.safetensors"
            if sha256(path.read_bytes()).hexdigest() != sealed[path.name]:
                raise ValueError("Changed predictions")
            curves[name] = load_file(path)["curve"]
        for name, outputs in curves.items():
            for kind, values in rule_scores(outputs, worlds).items():
                scores.setdefault(name, {}).setdefault(kind, []).append(values)
    return {name: {kind: torch.stack(rows).mean(0).tolist() for kind,rows in table.items()}
            for name, table in scores.items()}


if __name__ == "__main__":
    from argparse import ArgumentParser
    import json
    from pathlib import Path
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(2)
    print(json.dumps(breakdown(parser.parse_args().folder), indent=2, allow_nan=False))
