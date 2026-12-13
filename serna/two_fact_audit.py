"""Write two independent sets of fast weights, then recall in a fresh process."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .reading import _normalize
from .span_memory import decode, load_source
from .two_fact import ROW, correct, encode, from_file, score, texts
from .two_fact_data import Episode, episodes


COUNT, SEED = 64, 78361
MODELS = tuple(f"{mode}-{seed}" for seed in (7, 19, 41) for mode in ("joint", "final"))
WORLDS = ("standard", "rotate_owners", "rotate_places", "both")
FIELDS = ("ownership", "parking")


def cases() -> dict[str, list[Episode]]:
    panels = {k: episodes(COUNT, SEED, split=k)
              for k in ("standard", "nonce", "new_colors", "reversed", "reworded")}
    for variant in (*WORLDS[1:], "reorder"):
        panels[variant] = episodes(COUNT, SEED, split="standard", variant=variant)
    return panels


def _metadata(identity, field):
    return dict(identity=identity, field=field, seed=str(SEED), count=str(COUNT))


def write_stage(net, tok, panels, field, path, identity, device):
    if field not in FIELDS:
        raise ValueError("Expected ownership or parking facts")
    if path.exists():
        raise FileExistsError(path)
    weights = {}
    for key, rows in panels.items():
        events = encode(tok, texts(rows, field), device).reshape(len(rows), 3, -1)
        weights[key] = net.write(events).contiguous()
    save_file(weights, path, metadata=_metadata(identity, field))


def load_stage(path, panels, field, identity, device):
    with safe_open(path, framework="pt", device=str(device)) as saved:
        if saved.metadata() != _metadata(identity, field) or set(saved.keys()) != set(panels):
            raise ValueError(f"Incompatible audit weights in {path}")
        weights = {key: saved.get_tensor(key) for key in panels}
    for key, w in weights.items():
        if w.shape != (len(panels[key]), 3, ROW) or not torch.isfinite(w).all():
            raise ValueError(f"Invalid weights for {key} in {path}")
    return weights


def banks(ownership, parking):
    result = {k: torch.cat((own, parking[k]), dim=1) for k, own in ownership.items()}
    own, park = ownership["standard"], parking["standard"]
    result.update(
        missing_ownership=park,
        missing_parking=own,
        shuffled=result["standard"].roll(1, 0),
        shuffled_ownership=torch.cat((own.roll(1, 0), park), dim=1),
        shuffled_parking=torch.cat((own, park.roll(1, 0)), dim=1),
    )
    return result


def _counts(hits, labels):
    positive = [ok for ok, label in zip(hits, labels, strict=True) if label != "unknown"]
    return dict(n=len(hits), exact=sum(hits), positive=sum(positive), positives=len(positive),
                absent=sum(hits)-sum(positive),
                complete=sum(all(hits[i:i+4]) for i in range(0, len(hits), 4)))


def evaluate(panels, predictions):
    """Ablations use the original labels. A paired hit requires all four worlds."""
    report = {}
    paired = {}
    for key, (owners, answers) in predictions.items():
        rows = panels.get(key, panels["standard"])
        links, places = texts(rows, "links"), texts(rows, "answers")
        report[key] = dict(owners=score(owners, links), answers=score(answers, places),
                           one_read=score(owners, places),
                           abstentions=sum(_normalize(a) == ["unknown"] for a in answers))
        if key in WORLDS:
            paired[key] = (correct(owners, links), correct(answers, places))
    labels = texts(panels["standard"], "answers")
    owner_ok, answer_ok = ([all(group) for group in zip(*(paired[k][i] for k in WORLDS), strict=True)]
                           for i in (0, 1))
    report["counterfactual"] = dict(
        owners=_counts(owner_ok, labels), answers=_counts(answer_ok, labels),
        joint=_counts([a and b for a, b in zip(owner_ok, answer_ok, strict=True)], labels),
    )
    order = dict(n=len(labels))
    for i, name in enumerate(("owners", "answers")):
        pairs = zip(predictions["standard"][i], predictions["reorder"][i], strict=True)
        order[name + "_changed"] = sum(_normalize(a) != _normalize(b) for a, b in pairs)
    report["order"] = order
    return report


def recall(net, tok, panels, memories, device):
    queries = {key: encode(tok, texts(rows, "questions"), device) for key, rows in panels.items()}
    predictions = {}
    for key, bank in memories.items():
        first, second = net.read(bank, queries.get(key, queries["standard"]))
        predictions[key] = (decode(tok, first), decode(tok, second))
    return evaluate(panels, predictions)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    cache, tok = load_source(args.cache, args.device)
    panels = cases()
    args.output.mkdir(parents=True, exist_ok=True)
    source = hashlib.sha256(args.cache.with_suffix(".json").read_bytes() + tok.to_str().encode())
    source.update(Path(__file__).with_name("two_fact_data.py").read_bytes())
    report = {}
    for name in MODELS:
        path = args.models / f"{name}.safetensors"
        fingerprint = source.copy()
        fingerprint.update(path.read_bytes())
        identity = fingerprint.hexdigest()
        net = from_file(cache, tok, path, args.device)
        paths = {f: args.output / f"{name}-{f}.safetensors" for f in FIELDS}
        if args.stage in FIELDS:
            write_stage(net, tok, panels, args.stage, paths[args.stage], identity, args.device)
            print(name, "wrote", paths[args.stage].name, flush=True)
            continue
        memories = banks(*(load_stage(paths[f], panels, f, identity, args.device) for f in FIELDS))
        stats = recall(net, tok, panels, memories, args.device)
        report[name] = stats
        print(name, "owner / destination / complete",
              {k: (stats[k]["owners"]["exact"], stats[k]["answers"]["exact"],
                   stats[k]["answers"]["complete"]) for k in (*memories, "counterfactual")},
              "one read", stats["standard"]["one_read"]["exact"], stats["order"], flush=True)
    if report:
        with (args.output / "report.json").open("x") as file:
            json.dump(report, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*FIELDS, "recall"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args())
