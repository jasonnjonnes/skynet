"""Score sealed language forecasts. The learner never receives these labels."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from safetensors.torch import load
import torch

from .grounded_world import course


ARMS = ("natural", "adam", "sleep", "association")
STAGES = ("first", "second", "cold", "retained", "restart")
SINGLE = ("retained", "restart")


def _read(folder, name, hashes):
    blob = (folder / name).read_bytes()
    if sha256(blob).hexdigest() != hashes.get(name):
        raise ValueError(f"Missing or changed seal for {name}")
    return load(blob)


def _predictions(record, stage, panel, length, n):
    """Require hard predictions in the full response space, including other languages."""
    prefix = f"{stage}_{panel}_"
    event = record.get(prefix + "understand")
    text = record.get(prefix + "say")
    for value in (event, text):
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != torch.long or value.shape != (length, n, 3)):
            raise ValueError(f"Invalid or missing predictions for {stage} {panel}")
    width = 1 if panel == "words" else 3
    if not (((text[..., :width] >= 0) & (text[..., :width] < 200)).all()
            and (text[..., width:] == -1).all()):
        raise ValueError("Invalid utterance or padding")
    return event, text


def _fraction(mask):
    return mask.double().flatten(1).mean(1)


def _pair(mask):
    return _fraction(mask.unflatten(1, (-1, 2)).all(-1))


def _metrics(record, stage, exam, steps):
    length = 1 if stage in SINGLE else steps
    words, commands = exam.words, exam.commands
    event, said = _predictions(record, stage, "words", length, len(words.text))
    a, v, b = event.unbind(-1)
    noun = (a >= 0) & (a < 80) & (v == -1)
    verb = (v >= 0) & (v < 20) & (a == -1)
    if not ((noun | verb) & (b == -1)).all():
        raise ValueError("A vocabulary response must denote one object or action")
    # A valid noun offered for a verb counts as an error, not a malformed response.
    names = words.event[:, 0] >= 0
    understood = (event == words.event).all(-1)
    spoken = (said == words.text).all(-1)

    event, said = _predictions(record, stage, "commands", length, len(commands.text))
    a, v, b = event.unbind(-1)
    scene = commands.scene
    if not ((a != b) & (v >= 0) & (v < 20) & (a[..., None] == scene).any(-1)
            & (b[..., None] == scene).any(-1)).all():
        raise ValueError("Commands require two distinct scene participants and one action")
    if (not torch.equal(scene[::2], scene[1::2])
            or not torch.equal(commands.event[::2].flip(1), commands.event[1::2])
            or not torch.equal(commands.text[::2].flip(1), commands.text[1::2])):
        raise ValueError("Command panel lacks paired role reversals")
    matches = event == commands.event
    tokens = said == commands.text
    exact = matches.all(-1)
    utterance = tokens.all(-1)
    return dict(
        vocab=_fraction(understood), nouns=_fraction(understood[:, names]),
        verbs=_fraction(understood[:, ~names]), say_vocab=_fraction(spoken),
        command=_fraction(exact), pair=_pair(exact),
        actor=_fraction(matches[..., 0]), action=_fraction(matches[..., 1]),
        patient=_fraction(matches[..., 2]),
        reversed=_fraction((event == commands.event.flip(1)).all(-1)),
        say_command=_fraction(utterance), say_pair=_pair(utterance), say_token=_fraction(tokens),
    )


def _summary(values):
    return dict(mean=values.mean(0).tolist(), by_seed=values.tolist())


def _delta(values):
    return dict(**_summary(values), wins=int((values > 1.e-12).sum()),
                losses=int((values < -1.e-12).sum()), ties=int((values.abs() <= 1.e-12).sum()))


def _contrasts(curves, budgets):
    """Compare L2 with an independent start on that same L2, never L1 vs L2."""
    def changes(stage, metric):
        return curves[stage][metric][:, -1] - curves["first"][metric][:, -1]

    out = {"bwt": {}, "restart_delta": {}, "transfer": {}}
    for metric in curves["first"]:
        out["bwt"][metric] = changes("retained", metric)
        out["restart_delta"][metric] = changes("restart", metric)
        diff = curves["second"][metric] - curves["cold"][metric]
        # Integrate over the actual number of examples, since intervals vary.
        out["transfer"][metric] = dict(
            auc=torch.trapezoid(diff, budgets, dim=1) / budgets[-1],
            final=diff[:, -1], gain=diff[:, -1] - diff[:, 0])
    return out


def _compare(curves, contrasts, a, b):
    result = {}
    for stage in STAGES:
        result[stage] = {m: _delta(v[:, -1] - curves[b][stage][m][:, -1])
                         for m, v in curves[a][stage].items()}
    for label in ("bwt", "restart_delta"):
        result[label] = {m: _delta(v - contrasts[b][label][m])
                         for m, v in contrasts[a][label].items()}
    result["transfer"] = {
        m: {k: _delta(t - contrasts[b]["transfer"][m][k]) for k, t in values.items()}
        for m, values in contrasts[a]["transfer"].items()}
    return result


@torch.no_grad()
def grade(folder: Path):
    """All metrics are fractions. Seed is the unit of comparison, never a single word."""
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "sealed.json").read_text())["files"]
    seeds, arms, budgets = (plan[k] for k in ("seeds", "arms", "budgets"))
    if (not seeds or any(type(x) is not int for x in seeds) or len(set(seeds)) != len(seeds)
            or sorted(arms) != sorted(ARMS) or len(budgets) < 2 or budgets[0] != 0
            or any(type(x) is not int for x in budgets)
            or any(a >= b for a, b in zip(budgets, budgets[1:]))):
        raise ValueError("Invalid seeds, trial arms or observation budgets")
    rows = {arm: {s: [] for s in STAGES} for arm in arms}
    flags = []
    for seed in seeds:
        exams = [course(seed, language) for language in (0, 1)]
        if any(budgets[-1] > len(exam.study.text) for exam in exams):
            raise ValueError("More observations than the course contains")
        for arm in arms:
            record = _read(folder, f"{seed}-{arm}.safetensors", hashes)
            for stage in STAGES:
                exam = exams[int(stage in ("second", "cold"))]
                values = _metrics(record, stage, exam, len(budgets))
                if stage in ("first", "cold"):
                    # Exact mastery of a randomized lexicon without any exposure
                    # warrants investigation. This cannot detect every kind of leakage.
                    for metric in ("vocab", "say_vocab", "command", "say_command"):
                        if values[metric][0] == 1:
                            flags.append(dict(seed=seed, arm=arm, stage=stage, metric=metric))
                rows[arm][stage].append(values)
    x = torch.tensor(budgets, dtype=torch.float64)
    curves, contrasts, result = {}, {}, {}
    for arm in arms:
        curves[arm] = {
            stage: {m: torch.stack([row[m] for row in series]) for m in series[0]}
            for stage, series in rows[arm].items()}
        result[arm] = {s: {m: _summary(v) for m, v in data.items()}
                       for s, data in curves[arm].items()}
        contrasts[arm] = _contrasts(curves[arm], x)
        for key in ("bwt", "restart_delta"):
            result[arm][key] = {m: _delta(v) for m, v in contrasts[arm][key].items()}
        result[arm]["transfer"] = {
            m: {k: _delta(v) for k, v in d.items()}
            for m, d in contrasts[arm]["transfer"].items()}
    paired = {f"{a}-{b}": _compare(curves, contrasts, a, b)
              for a, b in combinations(("sleep", "natural", "adam", "association"), 2)}
    return dict(seeds=seeds, budgets=budgets, arms=result, paired=paired,
                perfect_without_examples=flags)
