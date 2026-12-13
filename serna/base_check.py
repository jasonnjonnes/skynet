"""Compare a reopened integrated base to the pre-migration language and world exams."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .base import load_base, activate
from .continual_language import _calibration_exclusions, _fingerprint, _panel
from .core_transfer import GROUPS, evaluate
from .language import _logits, _precision
from .studio_regional import RegionalChat


@torch.no_grad()
def compare(base, store, data):
    """For migration parity only. No exam inputs or results are written into Serena."""
    tok, net, table = base.tokenizer, base.net, base.table
    reference = json.loads((store / "serena-core-584203/joint-check.json").read_text())
    old = reference["exam"]
    report = json.loads((store / "serena-core-361921/language-core/results.json").read_text())
    excluded, used = _calibration_exclusions(store / "serena-advisory/speech.json", data, tok, 32)
    _, _, seen, _, used = _panel(data, tok, "train", 44, 32, excluded, used, distinct_prompts=True)
    rows = _panel(data, tok, "validation", 64, 32, set(seen) | excluded, used,
                  distinct_prompts=True)[0][32:].to(table.device)
    if _fingerprint(rows) != report["heldout"]["sha256"]:
        raise ValueError("The saved language panel could not be reproduced")
    with _precision(table.device):
        scores = torch.cat([_logits(base.core, r[:, :-1], base.system.vocabulary).float()
                            for r in rows.split(4)])
    nll = float(F.cross_entropy(scores.flatten(0, 1), rows[:, 1:].flatten()))
    hits = int((scores.argmax(-1) == rows[:, 1:]).sum())
    exam = evaluate(net, table, seed=old["seed"], n=old["n"])
    same = (exam["panel_sha256"] == old["panel_sha256"]
            and all(exam[k]["correct"] == old[k]["correct"] for k in GROUPS))
    return dict(world_masks_match=same, repeat=exam["repeat"]["accuracy"],
                language_correct=hits, language_total=scores.shape[0]*scores.shape[1],
                nll=nll, language_match=hits == reference["correct"]
                and abs(nll-reference["nll"]) < 1e-5)


def exercise(base):
    """Run the live access paths and then advance a disposable in-memory branch."""
    chat = RegionalChat(base)
    reply, first = chat.complete("Your name is Serena.", None, max_tokens=4)
    next_chat = chat.resume(None, chat.consolidated(first))
    if not torch.equal(first.memory.slow, next_chat.memory.slow):
        raise RuntimeError("New chat lost slow weights")
    result = dict(reply=reply, slow_nonzero=int(next_chat.memory.slow.count_nonzero()),
                  reader=asdict(base.reader.read("Which room is bright?", "The hall is bright.",
                                                 "The kitchen is dark.")))
    print("Chat and report selection", result, flush=True)
    teacher = base.teacher()
    forecast = teacher.predict("The sky is")
    result["teacher"] = teacher.correct(forecast["ticket"], " blue.", per_region=64)
    print("Teacher", result["teacher"], flush=True)
    result["speech_sleep"] = base.speech_sleep(["A cloud can bring rain.", "Rain falls from clouds."])
    print("Speech feedback", result["speech_sleep"], flush=True)
    before = [p.detach().clone() for p in base.net.writer.parameters()]
    stats = base.sleep()
    result["sleep"] = dict(cycle=stats["cycle"], edited=stats["edited"],
                           replay=stats["replay"], library=stats["library"],
                           writer_changed=sum(int((p != w).sum()) for p, w in
                                              zip(base.net.writer.parameters(), before, strict=True)))
    print("Sleep", result["sleep"], flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".serna"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exercise", action="store_true")
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Loading standalone generation", flush=True)
    base = load_base(args.path)
    status = base.status()
    print("Reopened", status, flush=True)
    results = compare(base, args.store, args.data)
    print("Reproduction", results, flush=True)
    report = dict(status=status, checks=results)
    if not results["language_match"] or not results["world_masks_match"]:
        raise RuntimeError("Migration changed a regression panel")
    if args.exercise:
        report["disposable"] = exercise(base)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    if args.activate:
        # Activation references only the original on-disk generation.
        activate(base)
        print("Activated", base.root, flush=True)


if __name__ == "__main__":
    main()
