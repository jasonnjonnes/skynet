"""Paired integrated writer exams and disposable metaplasticity checks."""
from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from safetensors.torch import load_file
import torch

from .base import POINTER, _digest, _read, activate, load_base, verify_files
from .base_check import compare
from .custom_io import writer_history
from .hybrid_check import exercise, without_original
from .hybrid_writer import HybridWriter
from .metaplastic import MetaWriter
from .skill_progress import WRITER_GROUPS, writer_curve
from .studio_regional import RegionalChat
from .world_development import examples


SEEDS = (176902, 176903, 176904)


def _weights(study, plan, name):
    path = study / f"{name}.safetensors"
    if _digest(path) != plan["sha256"][name]:
        raise ValueError(f"Incorrect {name} writer checksum")
    saved = load_file(path)
    if not all(v.isfinite().all() for v in saved.values()):
        raise ValueError(f"Nonfinite {name} writer weights")
    return saved


def _match(writer, expected):
    actual = writer.state_dict()
    if actual.keys() != expected.keys() or any(
            v.dtype != expected[k].dtype or not torch.equal(v.cpu(), expected[k])
            for k, v in actual.items()):
        raise RuntimeError("The integrated writer differs from its study checkpoint")


def _plan(base, study):
    base._check()
    plan = _read(study / "plan.json")
    if (type(base.net.writer) is not MetaWriter
            or plan["writer_architecture"] != MetaWriter.architecture
            or plan["parent"] != base.metadata["base_parent"]
            or base.metadata["writer_practice"]["sha256"] != plan["sha256"]["hybrid"]):
        raise ValueError("The active writer and study have different origins")
    if any(len(plan["training"][name]["history"]) != plan["steps"]
           for name in ("control", "hybrid")) or plan["steps"] < 1:
        raise ValueError("The writers did not receive equal amounts of practice")
    initial = _weights(study, plan, "initial")
    parent = _weights(study, plan, "parent")
    if any(not torch.equal(value, initial[key]) for key, value in parent.items()):
        raise ValueError("The new writer did not start with the parent controller")
    return plan


@torch.no_grad()
def transplants(base, study, plan, *, compose):
    """Run all three policies on identical observations without publishing history."""
    original = base.net.writer
    results = {}
    try:
        for name in ("parent", "control", "hybrid"):
            weights = _weights(study, plan, name)
            if name == "hybrid":
                arm = original
            else:
                with torch.random.fork_rng(devices=[]):
                    arm = HybridWriter()
                arm.load_state_dict(weights, strict=True)
                arm.to(base.table.device).eval().requires_grad_(False)
            _match(arm, weights)
            base.core.native_writer = base.system.optimizer = base.net.writer = arm
            # Detect in-place core edits without duplicating billions of weights.
            versions = [(p, p._version) for p in base.core.parameters()]
            guard = nullcontext() if compose else patch.object(
                base.net.circuits, "compose", side_effect=AssertionError("Unexpected composition"))
            with guard:
                curves = [writer_curve(base.net, base.table, seed=seed, n=8, compose=compose)
                          for seed in SEEDS]
            _match(arm, weights)
            if (not (arm is base.core.native_writer is base.system.optimizer is base.net.writer)
                    or any(p._version != version for p, version in versions)):
                raise RuntimeError("A read-only writer exam changed the model")
            scores = {metric: [mean(c[g][metric][i] for c in curves for g in WRITER_GROUPS)
                               for i in range(4)] for metric in ("accuracy", "logscore")}
            results[name] = dict(**scores, mean=mean(scores["accuracy"]), panels=curves)
            print(name, "compose", compose, scores["accuracy"], results[name]["mean"], flush=True)
    finally:
        base.core.native_writer = base.system.optimizer = base.net.writer = original
        base._check()
    return results


@torch.no_grad()
def _recall(base):
    """Hold content fixed and test the next update after a genuine chat reset."""
    chat = RegionalChat(base)
    writer = base.net.writer
    _, session = chat.complete("Ice melts into water.", None, max_tokens=0)
    fresh = chat.resume(None, chat.consolidated(session))
    memory = fresh.memory
    expected = writer.carry(session.memory)
    if (any(not torch.equal(v, getattr(memory, k)) for k, v in vars(expected).items())
            or memory.strategy[..., 1:16].any() or memory.trace.any() or memory.evidence.any()
            or memory.count.any() or fresh.counts.any() or fresh.monitor.any()
            or not torch.equal(memory.fast, memory.slow)):
        raise RuntimeError("Fresh chat did not recover exactly the permitted history")
    # A paired sensitivity probe. Neither proposed write is committed.
    cue, outcome = torch.ones_like(memory.fast[:, 0]), torch.ones_like(memory.fast[..., 0])
    kept, _ = writer.observe(memory, cue, outcome)
    reset, _ = writer.observe(memory.reset_to_slow(), cue, outcome)
    stats = dict(strategy_nonzero=int(memory.strategy[..., 16:].count_nonzero()),
                 protection_nonzero=int(memory.protection.count_nonzero()),
                 next_write_max_difference=float((kept.fast - reset.fast).abs().max()))
    if not all(stats.values()):
        raise RuntimeError("Retained history had no observable effect on a matched next write")
    return stats


@torch.no_grad()
def _lesson(base):
    """Exercise publication separately if autonomous exploration stopped early."""
    used = [item["inputs"] for item in base.net.foundation.replay]
    for seed in range(810025, 810125):
        x, y, q, t, _ = examples(seed, 2, base.net.bits, base.table.device, "stable")
        rows = torch.cat([*used, x[0, :8], q[0, :8]])
        if len(rows.unique(dim=0)) == len(rows):
            lesson = base.learn(x[:1, :8], y[:1, :8], q[:1, :8], (-q*t)[:1, :8])
            return dict(seed=seed, result=lesson)
    raise RuntimeError("Could not construct a separate disposable practice lesson")


def _exercise(base):
    writer = base.net.writer
    before = {k: v.clone() for k, v in writer.named_buffers()}
    report = exercise(base)
    if not report["investigation"]["consolidated"]:
        report["separate_publication_lesson"] = _lesson(base)
    published = writer_history(writer)
    for name in ("speech_profile", "world_profile", "predictor_profile"):
        value = getattr(writer, name)
        changed = int((value != before[name]).count_nonzero())
        if not changed or not value.isfinite().all() or not published[name]["nonzero"]:
            raise RuntimeError(f"Missing or invalid {name} after study")
        published[name]["changed"] = changed
    if not report["speech_sleep"]["post_reset_targets"]:
        raise RuntimeError("Speech sleep did not include post-reset learning")
    report["profiles"] = published
    report["compressed_recall"] = _recall(base)
    print("History", published, report["compressed_recall"], flush=True)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("base", "study", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    prior = POINTER.read_bytes() if POINTER.exists() else None
    with without_original():
        base = load_base(args.base)
        plan = _plan(base, args.study)
        report = dict(status=base.status(), parent=plan["parent"], sha256=plan["sha256"],
                      steps=plan["steps"], worlds_per_step=plan["worlds_per_step"])
        print("Loaded", base.identity, base.table.device, flush=True)
        report["transplants"] = transplants(base, args.study, plan, compose=True)
        report["no_composition"] = transplants(base, args.study, plan, compose=False)
        report["regression"] = compare(base, base.root.parent, POINTER.parent)
        print("Reproduction", report["regression"], flush=True)
        if not report["regression"]["language_match"]:
            raise RuntimeError("Unassisted language changed during writer migration")
        _match(base.net.writer, _weights(args.study, plan, "hybrid"))
        report["disposable"] = _exercise(base)
        report["original_blocked_during_hybrid"] = True
    payload = json.dumps(report, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    if args.activate:
        # Tests changed only the in-memory copy. Recheck the original files
        # and avoid superseding a concurrent change to the active generation.
        if verify_files(base.root)["identity"] != base.identity:
            raise RuntimeError("The on-disk generation changed during assessment")
        if (POINTER.read_bytes() if POINTER.exists() else None) != prior:
            raise RuntimeError("Another process selected a different generation")
        activate(base)
        print("Activated saved generation", base.root, flush=True)


if __name__ == "__main__":
    main()
