"""Lock paired predictions at each observation budget. No exam outcomes here."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from .circuit_experience import ResponseMonitor
from .circuit_panels import pack, panels
from .circuit_sleep import _advance
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import Subconscious, effect, forecast
from .wide_tables import tables


def learner(root, seed, cycle, arm, device):
    if arm not in ("wide", "restricted"):
        raise ValueError("Invalid learning branch")
    tag = f"{seed}-{cycle}" + (f"-{arm}" if cycle else "")
    model = Subconscious().to(device)
    model.load_state_dict(load_file(root/f"writer-{tag}.safetensors"))
    name = f"cues-{seed}-{cycle}" if cycle and arm == "wide" else "baseline"
    table = load_file(root/f"{name}.safetensors")["cues"].to(device)
    if table.shape != (4096, 79) or not table.isfinite().all():
        raise ValueError("Invalid core encoding")
    return model.eval().requires_grad_(False), table


def histories(panel, seed):
    """Empty memory per condition. Only the first 16 can precede a rule change."""
    clean = panel.y.flatten(0, 1)
    burst = clean.clone()
    rng = torch.Generator(device=clean.device).manual_seed(seed)
    flips = torch.rand(burst[:, 8:12].shape, device=clean.device, generator=rng) < .25
    burst[:, 8:12] *= 1-2*flips
    drift = torch.cat((panel.drift.flatten(0, 1), clean[:, 16:]), 1)
    return dict(clean=clean, noisy=panel.noisy.flatten(0, 1), drift=drift, burst=burst)


def answer(weights, q, encoded):
    return pack(torch.where(forecast(weights, encoded) > 0, -q, q)).short().cpu()


@torch.no_grad()
def predict(net, table, x, observed, q, budgets, *, initial=None, original_table=None, chunk=288):
    """An independent memory per button. The raw sign only converts flips to states."""
    if x.shape != observed.shape or len(q) != len(x) or max(budgets) != x.size(1):
        raise ValueError("Expected aligned histories, queries and budgets")
    snapshots = {str(n):[] for n in budgets}
    snapshots["slow"] = []
    weights, previous, toggled = [], [], []
    for i in range(0, len(x), chunk):
        s = slice(i, i+chunk)
        xs, query = x[s], q[s]
        cues, outcomes = table[pack(xs)], effect(xs, observed[s])
        qids = pack(query)
        encoded = table[qids]
        mem = net.empty(len(xs), xs.size(-1), table.size(1))
        monitor = ResponseMonitor()
        for count, (a,b) in enumerate(zip(cues.split(4,1), outcomes.split(4,1), strict=True), 1):
            mem, _ = _advance(net, mem, a, b, monitor.rate(mem, a, b))
            if 4*count in budgets:
                snapshots[str(4*count)].append(answer(mem.fast, query, encoded))
        if not all(torch.isfinite(t).all() for t in mem.tensors()):
            raise FloatingPointError("Invalid world memory")
        snapshots["slow"].append(answer(mem.slow, query, encoded))
        if initial is None:
            weights.append(mem.slow.cpu())
        else:
            # Test fixed, previously stored synapses against the new perception.
            previous.append(answer(initial[s].to(table), query, encoded))
        if original_table is not None:
            # Same final fast memory, restoring ONLY the old query encoding.
            toggled.append(answer(mem.fast, query, original_table[qids]))
    scores = {name:torch.cat(rows) for name, rows in snapshots.items()}
    frozen = torch.cat(weights) if weights else torch.cat(previous)
    return scores, frozen, torch.cat(toggled) if toggled else None


def lock(root, device):
    plan = json.loads((root/"plan.json").read_text())
    if not (root/"complete.json").exists():
        raise RuntimeError("Finish the practice-only phase before testing")
    start = monotonic()
    data = panels(device, worlds=plan["worlds"], offset=plan["offset"], variable=True)
    x, q = data.x.flatten(0,1), data.q.flatten(0,1)
    seen = histories(data, plan["noise_seed"])
    del data
    baseline = load_file(root/"baseline.safetensors")["cues"].to(device)
    controls = {}
    for condition in plan["conditions"]:
        values = tables(x, seen[condition], q, plan["budgets"])
        for arm, outputs in values.items():
            for stage, response in outputs.items():
                controls[condition, arm, stage] = response
    print("Three table controls locked", round(monotonic()-start, 1), flush=True)
    old = {}
    for cycle in range(plan["cycles"]+1):
        stored, audits = {}, {}
        for seed in plan["seeds"]:
            for (condition, arm, stage), value in controls.items():
                stored[f"{condition}/{seed}/{arm}/{stage}"] = value.clone()
            for arm in ("restricted", "wide"):
                if cycle == 0 and arm == "wide":
                    for key, value in list(stored.items()):
                        if f"/{seed}/restricted/" in key:
                            stored[key.replace("restricted", "wide")] = value.clone()
                    continue
                net, table = learner(root, seed, cycle, arm, device)
                for condition in plan["conditions"]:
                    tag = f"{condition}/{seed}"
                    outputs, frozen, toggled = predict(
                        net, table, x, seen[condition], q, plan["budgets"],
                        initial=old.get(tag), original_table=baseline if cycle and arm == "wide" else None)
                    for stage, response in outputs.items():
                        stored[f"{tag}/{arm}/{stage}"] = response
                    if not cycle:
                        old[tag] = frozen
                    elif arm == "wide":
                        audits[f"{tag}/retained"] = frozen
                        audits[f"{tag}/original_query"] = toggled
        save_new(root, f"cycle-{cycle}", stored)
        if audits:
            save_new(root, f"audit-{cycle}", audits)
        print("Cycle", cycle, "locked after", round(monotonic()-start, 1), "s", flush=True)
    dump(root/"locked.json", dict(seconds=monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(3)
    args = parser.parse_args()
    lock(args.store, args.device)
