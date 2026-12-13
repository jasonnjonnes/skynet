"""Write matrices and recall them in a separate Python process, with harder transfer tests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .association_trial import Association, datasets
from .reading import NAMES, PLACES, Question, _normalize


def challenges(seed, n=96):
    """No tuning on these examples. One independent stress dimension per set."""
    splits = datasets(seed, n)
    del splits["train"], splits["original"]
    rng = random.Random(531919)
    venues = ("museum", "attic", "harbor", "cinema", "bakery", "stadium", "office", "bridge")
    for _ in range(n):
        a, b, c, d, absent = rng.sample(NAMES, 5)
        x, y, z, w, last = rng.sample(PLACES, 5)
        u, v = rng.sample(venues, 2)
        for left, right in ((a, b), (b, a)):
            simple = f"{left} walked to the {x}. {right} walked to the {y}. {c} is in the {z}."
            for name, place, venue in ((left, x, u), (right, y, v)):
                def add(key, passage, who, answer):
                    splits.setdefault(key, []).append(Question(passage, f"Where is {who}?", (answer,)))
                add("four_people", f"{c} walked to the {z}. {left} walked to the {x}. "
                    f"{right} walked to the {y}. {d} walked to the {w}.", name, place)
                add("fronted", f"The {x} is where {left} went. The {y} is where {right} went. "
                    f"{c} is in the {z}.", name, place)
                add("new_places", f"{left} went to the {u}. {right} went to the {v}. "
                    f"{c} is in the {z}.", name, venue)
                detour = "after waiting for a very long time in the rain with a large crowd of people"
                add("long_gap", f"{left}, {detour}, went to the {x}. {right}, {detour}, went to the {y}.", name, place)
                add("moved", simple + f" Then {name} moved to the {last}.", name, last)
            for who in (d, absent):
                splits.setdefault("absent", []).append(Question(simple, f"Where is {who}?", ("unknown",)))
    return splits


def pack(tok, rows, device):
    ids = [torch.tensor(x.ids) for x in tok.encode_batch(rows, add_special_tokens=False)]
    return torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=tok.token_to_id("<pad>")).to(device)


def score(rows, guesses):
    correct = [_normalize(g) == _normalize(row.answers[0]) for row, g in zip(rows, guesses, strict=True)]
    return dict(correct=sum(correct), n=len(rows), sample=guesses[:4])


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    meta = json.loads(args.cache.with_suffix(".json").read_text())
    source = Path(meta["source"])
    if hashlib.sha256((source / "report.json").read_bytes()).hexdigest() != meta["source_digest"]:
        raise ValueError("Stale overlay")
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    cache = load_file(args.cache, device=args.device)
    seed = json.loads((source / "report.json").read_text())["seed"]
    sets = challenges(seed)
    if args.stage == "write":
        args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name in args.models:
        model = Association(cache, tok.token_to_id("<pad>"), delta=name.startswith("delta-")).to(args.device).eval()
        model.load_state_dict(load_file(args.models_dir / (name + ".safetensors"), device=args.device))
        path = args.output / (name + ".safetensors")
        if args.stage == "write":
            # No answer or question sent into write. Store only one tensor per condition.
            records = {k: model.write(pack(tok, ["Passage: " + r.passage for r in rows], args.device))
                       for k, rows in sets.items()}
            save_file(records, path)
            print("Saved", name, list(records), flush=True)
            continue
        banks = load_file(path, device=args.device)
        result = {}
        for k, rows in sets.items():
            q = pack(tok, ["Question: " + r.question for r in rows], args.device)
            memory = banks[k]
            guesses = model.generate(tok, memory, q)
            result[k] = score(rows, guesses)
            if k == "fresh":
                swapped = torch.arange(len(rows), device=args.device) ^ 2
                guesses_swap = model.generate(tok, memory[swapped], q)
                result["follows_swap"] = score([rows[i ^ 2] for i in range(len(rows))], guesses_swap)
                result["empty"] = score(rows, model.generate(tok, torch.zeros_like(memory), q))
            if k == "absent":
                result[k]["known_place"] = sum(" ".join(_normalize(g)) in PLACES for g in guesses)
                result[k]["guesses"] = Counter(guesses).most_common(12)
        print(name, {k: v["correct"] for k, v in result.items()}, flush=True)
        summary[name] = result
    if summary:
        with (args.output / "report.json").open("x") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["write", "recall"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", default=["ordered-7", "ordered-19", "ordered-41"])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    run(p.parse_args())
