"""Recollection-guided inquiry and a controlled comparison of two update rules."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file, save_file
import torch

from .base import load_base
from .continuous_metrics import BUDGETS, grade
from .gradient_control import GradientControl
from .learner_generations import branch, Config, transplant, _versions, _verify
from .pathway_exam import _arm
from .recall_inquiry import RecallPolicy, alternatives, reinstate
from .recall_lessons import lessons
from .subconscious import effect
from .uncapped_study import fingerprint, pristine, save


# Each seed is a new curriculum, with independent rules and observations.
DEV = 421333
PRACTICE = (421369, 421381, 421397, 421409)
TEST = (421423, 421433, 421447, 421459, 421469, 421483, 421493, 421501)
ARMS = ("natural", "backprop", "natural_fit", "backprop_fit")
RATES = (.003, .03, .15, .5)
COST = .001


def fresh(net, links):
    """Only fast associative weights cross this boundary, no transcript or other state."""
    state = net.empty(len(links.links), infer_context=True)
    return replace(state, working=replace(state.working, associations=links))


@torch.no_grad()
def learn(net, table, worlds, lr, probe=True, *, control=None):
    """One stream through six lessons. Private questions are never observed."""
    state = net.empty(len(worlds[0].x), infer_context=True, associate=True)
    if lr is not None:
        if control is not None:
            raise ValueError("Select just one local update")
        control = GradientControl(lr)
    curves = []
    for w in worlds:
        prior = 0
        row = []
        for n in BUDGETS:
            if n:
                x, y = w.x[:, prior:n].to(table.device), w.y[:, prior:n].to(table.device)
                state, _ = net.observe(state, x, y, table, local_update=control)
            if probe:
                row.append(net.predict(state, w.q.to(table.device), table))
            prior = n
        if probe:
            curves.append(torch.stack(row, 1))
    total = len(worlds) * BUDGETS[-1]
    if (not (state.memory.count == total).all() or state.experience.x.size(1) != total
            or state.events != len(worlds) * (len(BUDGETS) - 1)
            or isinstance(control, GradientControl) and (control.readings, control.updates) != (total, total)):
        raise RuntimeError("Lost observations or unexpected number of updates")
    if not state.memory.fast.isfinite().all() or not state.working.associations.links.isfinite().all():
        raise FloatingPointError("Invalid learned state")
    return state.working.associations, torch.stack(curves).cpu() if probe else None


def tune(net, table):
    """Choose Adam's rate only on development lessons before opening test worlds."""
    worlds = lessons(DEV)
    scores = []
    for rate in RATES:
        _, curves = learn(net, table, worlds, rate)
        rows = [grade(c, w.truth, w.active) for w, c in zip(worlds, curves, strict=True)]
        scores.append(sum(r["curve"][-1] for r in rows) / len(rows))
    return dict(lr=RATES[scores.index(max(scores))], final=scores)


def reveal(cue, which, source):
    rows, = (which != cue.size(1)).nonzero(as_tuple=True)
    selected = which[rows]
    if (cue[rows, selected] != 0).any():
        raise ValueError("Requested a previously visible detail")
    seen = cue.clone()
    seen[rows, selected] = source[rows, selected]
    return seen


@torch.no_grad()
def practice_choices(net, table, links, worlds):
    """Replay only experienced transitions. No exam, rule or diagnostic labels."""
    state = fresh(net, links)
    rows, gains = [], []
    for w in worlds:
        source = w.x[:, 0].to(table.device)
        mask = w.hidden.to(table.device)
        cue = source.masked_fill(mask, 0.)
        current = reinstate(state, cue)
        # Commit the signals before measuring any consequence.
        features = alternatives(net, current, cue)[mask].view(len(cue), -1, 24)
        options = mask.nonzero()[:, 1].view(len(cue), -1)
        x = w.x[:, 8:].to(table.device)
        target = (effect(x, w.y[:, 8:].to(table.device)) > 0).float()

        def error(s):
            p = net.predict(s, x, table, core=False).sigmoid()
            return (p - target).square().mean((1, 2))

        baseline = error(current)
        after = [error(reinstate(state, reveal(cue, pos, source))) for pos in options.unbind(1)]
        rows.append(features)
        gains.append(baseline[:, None] - torch.stack(after, 1))
    return torch.cat(rows), torch.cat(gains)


@torch.no_grad()
def recall(net, table, links, worlds, policy, seed, shared):
    """Select before forecasting. Each delayed test starts with the same weights."""
    state = fresh(net, links)
    version = links.links._version
    rng = torch.Generator().manual_seed(seed + 8000000)
    lottery = torch.rand(3, len(links.links), net.bits, generator=rng).to(table.device)
    report = []
    for i, w in enumerate(worlds):
        full = w.x[:, 0].to(table.device)
        mask = w.hidden.to(table.device)
        cue = full.masked_fill(mask, 0.)
        partial = reinstate(state, cue)
        chosen, search = net.recollect(state, cue, table,
            lambda rows, sensors: full[rows, sensors], policy=policy, cost=COST)
        actions = search.actions[:, 0]
        random = lottery[i % 3].masked_fill(~mask, -1).argmax(1)
        random = torch.where(actions == net.bits, actions, random)
        common = actions if shared is None else shared[i].to(table.device)
        if not torch.equal(search.cue, reveal(cue, actions, full)):
            raise RuntimeError("Wrong sensory observation")
        # Reread the original incomplete cue after clearing even the latest
        # active reminder. Keep only the updated sensory-to-sensory weights.
        again = reinstate(fresh(net, chosen.working.associations), cue)
        arms = (state, partial, chosen, reinstate(state, reveal(cue, random, full)),
                reinstate(state, full), reinstate(state, reveal(cue, common, full)))
        q = w.q.to(table.device)
        scores = torch.stack([net.predict(s, q, table, core=False) for s in arms], 1)
        replay = net.predict(again, q, table, core=False)
        report.append(dict(recall=scores, replay=replay, actions=actions, random=random,
                           shared=common, offers=search.values[:, 0]))
    if version != links.links._version:
        raise RuntimeError("Delayed trial contaminated the next trial")
    return {k: torch.stack([r[k] for r in report]).cpu() for k in report[0]}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def stack(rows):
    return {key: torch.stack([r[key] for r in rows]) for key in rows[0]}


def set_writer(base, folder):
    info = json.loads((folder / "training.json").read_text())
    if (info["parent"] != base.identity or info["index"] != 0 or info["width"] != 2048
            or info["mode"] != "loop" or len(info["hashes"]) != 4):
        raise ValueError("Expected the first previously practiced expanded writer")
    writer = branch(base, 2048, Config(), 0)
    if fingerprint(writer) != info["initial"]:
        raise ValueError("Unmatched writer origin")
    transplant(writer, folder / "writer-3.safetensors", info["hashes"][3])
    writer.requires_grad_(False).eval()
    return info["hashes"][3]


def run(base, archive, output):
    base._check()
    output.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    def note(message):
        print(f"{perf_counter()-start:.1f}s {message}", flush=True)
    locked = _versions(base)
    if set(TEST) & {DEV, *PRACTICE} or len(set(TEST)) != len(TEST):
        raise ValueError("Reused lessons")
    save(output / "plan.json", dict(parent=base.identity, arms=ARMS, rates=RATES, dev=DEV,
         practice=PRACTICE, exam=TEST, budgets=BUDGETS, cost=COST,
         primary="balanced focal test accuracy at 16 observations without circuit fit",
         delayed="same one-detail actions, fresh state with associative weights only",
         inquiry="diagnostic detail chosen and recall vs equal-cost random"))
    sealed = {}
    with pristine(base):
        saved = set_writer(base, archive / "0-2048-loop")
        net, table = base.net, base.table
        writer_id = fingerprint(net.writer)
        note("Expanded writer verified. Starting separate development runs.")
        with _arm(base, False, False):
            calibration = {}
            for fit in (False, True):
                net.skills.compose = fit
                calibration[fit] = tune(net, table)
                note(f"Fit={fit} development {calibration[fit]}")
            policy = RecallPolicy().to(table.device)
            pairs = []
            for i, seed in enumerate(PRACTICE):
                fit = net.skills.compose = i >= 2
                lr = calibration[fit]["lr"] if i % 2 else None
                worlds = lessons(seed)
                links, _ = learn(net, table, worlds, lr, probe=False)
                pairs.append(practice_choices(net, table, links, worlds))
            loss = policy.sleep(*(torch.cat(v) for v in zip(*pairs, strict=True)))
            policy_file = output / "inquiry.safetensors"
            save_file(policy.state_dict(), policy_file)
            policy.load_state_dict(load_file(policy_file))
            policy_id = fingerprint(policy)
            save(output / "training.json", dict(calibration=calibration, practice_loss=loss,
                 practice_decisions=int(policy.visits), policy=checksum(policy_file),
                 writer=saved, state=writer_id))
            note(f"Policy sleep completed on {policy.visits.item()} practice decisions")
            for i, seed in enumerate(TEST):
                worlds = lessons(seed)
                for arm in ARMS:
                    fit = net.skills.compose = arm.endswith("_fit")
                    natural = arm.startswith("natural")
                    lr = None if natural else calibration[fit]["lr"]
                    if natural:
                        common = None
                    links, curve = learn(net, table, worlds, lr)
                    rows = recall(net, table, links, worlds, policy, seed, common)
                    if natural:
                        common = rows["actions"]
                    if fingerprint(net.writer) != writer_id or fingerprint(policy) != policy_id:
                        raise RuntimeError("Practice continued on test data")
                    path = output / f"{i}-{arm}.safetensors"
                    save_file(dict(curve=curve, **rows), path)
                    sealed[path.name] = checksum(path)
                    del links
                note(f"Sealed curriculum {i+1} / {len(TEST)}")
    _verify(base, locked)
    save(output / "sealed.json", dict(parent=base.identity, seconds=perf_counter()-start, files=sealed))
    grade_saved(output)
    note("Graded all four arms")


def grade_saved(folder):
    from .lesson_grade import summarize
    plan = json.loads((folder / "plan.json").read_text())
    sealed = json.loads((folder / "sealed.json").read_text())
    if plan["parent"] != sealed["parent"] or plan["arms"] != list(ARMS) or plan["exam"] != list(TEST):
        raise ValueError("Unmatched experiment")
    def read(i, arm):
        path = folder / f"{i}-{arm}.safetensors"
        if checksum(path) != sealed["files"][path.name]:
            raise ValueError("Changed result")
        return load_file(path)
    data = {a: stack([read(i,a) for i in range(len(TEST))]) for a in ARMS}
    summary = summarize(data, TEST)
    save(folder / "results.json", summary)
    for arm, scores in summary["arms"].items():
        print(arm, {k: round(100*scores[k]["mean"], 2) for k in
            ("curve_0", "early", "final", "recall_partial", "recall_chosen",
             "recall_random", "recall_full", "recall_shared", "replay", "seek", "diagnostic")})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(90567)
    torch.use_deterministic_algorithms(True, warn_only=True)
    run(load_base(), args.archive, args.output)
