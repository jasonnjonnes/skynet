"""Short paired comparison on a private copy of a saved Serena generation."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch

from .base import load_base
from .language_school_writer import Classroom
from .receptive_data import pair
from .receptive_exam import evaluate
from .receptive_learning import practice
from .studio_regional import RegionalChat


def audit(tokenizer, split, count, seed):
    """Both worlds must give the model the same bag of actual input IDs."""
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    for i in range(count):
        a, b = pair(split, i, seed)
        left, right = ids(a.facts[0]), ids(b.facts[0])
        if (left == right or Counter(left) != Counter(right)
                or ids(" "+a.answer) == ids(" "+a.foil)):
            raise ValueError(f"Unmatched tokenization in {split} pair {i}")


def run(base, output, *, pairs=8, lessons=8, seed=7, save_child=False):
    if min(pairs, lessons) < 1:
        raise ValueError("Positive held-out and practice pair counts required")
    audit(base.tokenizer, "test", pairs, seed)
    audit(base.tokenizer, "train", lessons, seed)
    output.mkdir(parents=True, exist_ok=False)
    start = monotonic()

    def report(label, data):
        with (output/(label+".json")).open("x",encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False, indent=2)

    summary = dict(parent=base.identity, pairs=pairs, lessons=lessons, seed=seed)
    report("plan", summary)

    def check(label, associative):
        exam = evaluate(RegionalChat(base, associative=associative), "test", pairs, seed)
        report(label, exam)
        summary[label] = exam["summary"]
        print(label, exam["summary"], flush=True)

    # No fitting or selection between the two baseline reads.
    check("original", False)
    check("associative", True)
    student = Classroom(base)
    with (output/"lessons.jsonl").open("x", encoding="utf-8") as log:
        for i in range(lessons):
            result = practice(student, i, seed)
            log.write(json.dumps(result, allow_nan=False)+"\n")
            log.flush()
            sleep = result["sleep"]
            print("practice",i,result["topic"],"gain",sleep["gain"],"reads",sleep["reads"],
                  "changes",sleep["writer_changed"],sleep["memory_changed"],sleep["actions"]["changed"],
                  flush=True)
    check("practiced", True)
    if save_child:
        base.refresh()
        base.metadata["receptive_practice"] = dict(parent=base.identity, pairs=lessons, seed=seed)
        summary["child"] = base.save(output/"base")
    summary["seconds_after_load"] = monotonic()-start
    if base.core.tokens.weight.is_cuda:
        summary["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report("summary", summary)
    return summary


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--pairs", type=int, default=8)
    cli.add_argument("--lessons", type=int, default=8)
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--save-child", action="store_true")
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(3)
    model = load_base(args.base, device=args.device)
    print("loaded",model.identity,flush=True)
    run(model,args.output,pairs=args.pairs,lessons=args.lessons,seed=args.seed,save_child=args.save_child)
