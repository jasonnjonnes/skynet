"""Fresh-process checks and paired writer transplants into the actual regional model."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import torch

from .archived_writer import ArchivedWriter
from .base import activate, load_base, _digest, _read
from .base_check import compare
from .circuit_panels import unpack
from .hybrid_comparison import _reopen
from .hybrid_writer import HybridWriter
from .skill_progress import WRITER_GROUPS, writer_curve
from .studio_regional import RegionalChat
from .subconscious import Subconscious, effect


@contextmanager
def without_original():
    """Turn accidental fallback into an exception, including during sleep."""
    with ExitStack() as stack:
        for cls in (ArchivedWriter,Subconscious):
            for name in ("__init__", "empty", "observe", "forward", "consolidate", "feedback"):
                if hasattr(cls,name):
                    stack.enter_context(patch.object(cls,name,side_effect=AssertionError(
                        f"Unexpected call to {cls.__name__}.{name}")))
        yield


@torch.no_grad()
def transplants(base, practice, seeds=(176902, 176903, 176904), n=8, *, compose=True):
    """The same core, empty matrices, matching questions, no recall or exam feedback."""
    plan = _read(practice / "plan.json")
    if (plan["parent"] != base.metadata["base_parent"]
            or plan["writer_architecture"] != HybridWriter.architecture):
        raise ValueError("Mismatched practice parent")
    writer = base.net.writer
    if type(writer) is not HybridWriter:
        raise ValueError("This check needs the independent hybrid generation")
    results = {}
    try:
        for name, weights, mode in (("original_initial", "original_initial", "original"),
                                    ("original", "original", "original"),
                                    ("pretrained", "pretrained", "pretrained"),
                                    ("archived", "archived", "archived"),
                                    ("fixed", "initial", "fixed"),
                                    ("initial_hybrid", "initial", "hybrid"),
                                    ("hybrid", "hybrid", "hybrid")):
            file = practice / (weights + ".safetensors")
            if _digest(file) != plan["sha256"][weights]:
                raise ValueError("Mismatched practice arm")
            with torch.random.fork_rng(devices=[]), ExitStack() as stack:
                if mode in ("hybrid", "fixed"):
                    stack.enter_context(without_original())
                if not compose:
                    stack.enter_context(patch.object(base.net.circuits, "compose",
                        side_effect=AssertionError("Unexpected fitted composition")))
                arm = _reopen(file,mode).to(base.table.device)
                if name == "hybrid":
                    saved = arm.state_dict()
                    if any(not torch.equal(saved[k], w) for k,w in writer.state_dict().items()):
                        raise ValueError("Base does not contain the expected writer")
                    arm = writer
                # Swap entire modules. Restore the sleep optimizer's owner before training.
                base.core.native_writer = base.system.optimizer = base.net.writer = arm
                curves = [writer_curve(base.net, base.table, seed=s, n=n, compose=compose)
                          for s in seeds]
            accuracy = [mean(c[family]["accuracy"][i] for c in curves for family in WRITER_GROUPS)
                        for i in range(4)]
            results[name] = dict(accuracy=accuracy, mean=mean(accuracy), panels=curves)
            print(name, "compose", compose, accuracy, mean(accuracy), flush=True)
    finally:
        base.core.native_writer = base.system.optimizer = base.net.writer = writer
        base._check()
    return results


@torch.no_grad()
def fresh_law(base):
    """Measure a novel rule with the library disconnected at scoring time."""
    coach = base.net.foundation
    rng = torch.Generator().manual_seed(253419)
    states = unpack(torch.randperm(4096, generator=rng)).to(base.table.device)
    used = torch.cat([record["inputs"] for record in coach.replay])
    states = states[~(states[:, None] == used).all(-1).any(1)]
    candidates, checks, exam = states[:32], states[32:48], states[48:112]
    def environment(row):
        out = row.clone()
        out[..., 2] = row[..., 1]*row[..., 4]
        out[..., 6] = -row[..., 9]
        out[..., 10] = torch.minimum(row[..., 0], row[..., 8])
        return out
    def read():
        pred = coach.raw(exam[None]).clone()
        correct = (pred > 0) == (effect(exam, environment(exam))[None] > 0)
        return dict(exact=int(correct.all(-1).sum()), bits=int(correct.sum()))
    before = read()
    state, choices, stopped = base.investigate(candidates, environment, budget=16)
    if len(choices) < 8:
        return dict(choices=choices, stopped=stopped, before=before, consolidated=False)
    report = base.consolidate(state, checks[None], environment(checks)[None])
    return dict(choices=choices, stopped=stopped, before=before, after=read(),
                training=report, questions=len(exam), consolidated=True)


def exercise(base):
    """Mutations here are disposable. Activation refers to the untouched files."""
    with torch.no_grad(), patch("torch.autograd.grad", side_effect=AssertionError("gradient")), \
            patch("torch.autograd.backward", side_effect=AssertionError("backward")), \
            patch("torch.linalg.solve", side_effect=AssertionError("linear solve")):
        chat = RegionalChat(base)
        reply, state = chat.complete("Your name is Serena.", None, max_tokens=4)
        fresh = chat.resume(None, chat.consolidated(state))
        if not torch.equal(fresh.memory.slow, state.memory.slow):
            raise RuntimeError("Chat lost slow weights")
        result = dict(reply=reply, slow_nonzero=int(fresh.memory.slow.count_nonzero()))
        teacher = base.teacher()
        ticket = teacher.predict("The sky is")["ticket"]
        teacher.predict("A dog can")
        result["teacher"] = teacher.correct(ticket, " blue.", per_region=64)
        result["investigation"] = fresh_law(base)
    print("Live", result, flush=True)
    result["speech_sleep"] = base.speech_sleep(["Water freezes into ice.", "Ice melts into water."])
    print("Speech sleep", result["speech_sleep"], flush=True)
    writer = base.net.writer
    before = deepcopy(writer.state_dict())
    with patch.object(base.net.encoder, "propose", side_effect=AssertionError("gradient proposal")):
        stats = base.sleep()
    updates = {k: int((v != before[k]).sum()) for k,v in writer.state_dict().items()}
    result["world_sleep"] = dict(cycle=stats["cycle"], regional=stats["regional"],
        edited=stats["edited"], replay=stats["replay"], library=stats["library"],
        lessons=stats["lesson_feedback"], writer_changed=sum(updates.values()),
        controller_changed=sum(n for k,n in updates.items() if k.startswith("controller.")))
    print("World sleep", result["world_sleep"], flush=True)
    if (not result["slow_nonzero"] or not result["teacher"]["study"]["changed"]
            or not result["speech_sleep"]["writer_changed"]
            or not result["world_sleep"]["controller_changed"] or not stats["edited"]):
        raise RuntimeError("An expected learning path was inactive")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--practice", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with without_original():
        base = load_base(args.path)
    report = dict(status=base.status())
    print("Loaded", base.identity, report["status"]["writer"], flush=True)
    report["transplants"] = transplants(base, args.practice)
    report["no_composition"] = transplants(base, args.practice, compose=False)
    with without_original():
        report["regression"] = compare(base, args.store, Path(".serna"))
        print("Reproduction", report["regression"], flush=True)
        if not report["regression"]["language_match"]:
            raise RuntimeError("Writer-only upgrade changed unassisted language scores")
        report["disposable"] = exercise(base)
    report["original_blocked_during_hybrid"] = True
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    if args.activate:
        activate(base)
        print("Activated saved generation", base.root, flush=True)


if __name__ == "__main__":
    main()
