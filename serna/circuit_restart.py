"""Three separate processes to exercise recall with consolidated matrices alone."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .circuit_baselines import predict
from .circuit_exam import learner_snapshots
from .circuit_panels import pack, panels
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious_sleep import SEEDS, writer


@torch.inference_mode()
def write(root, device):
    data = panels(device)
    x, y = (v[:, :, :16].flatten(0, 1) for v in (data.x, data.y))
    for seed in SEEDS:
        model = writer(root, seed, 1000, device)
        _, slow = learner_snapshots(model, x, y, (16,))[16]
        save_new(root, f"slow-{seed}", {"weights": slow.contiguous().cpu()})
    save_new(root, "restart-queries", {"q": data.q.flatten(0, 1).contiguous().cpu()})


@torch.inference_mode()
def read(root, device):
    query = load_file(root / "restart-queries.safetensors", device=device)["q"]
    answers = {}
    for seed in SEEDS:
        saved = load_file(root / f"slow-{seed}.safetensors", device=device)
        if set(saved) != {"weights"}:
            raise RuntimeError("Unexpected persistent state")
        answers[str(seed)] = pack(predict(saved["weights"], query)).short().cpu()
    save_new(root, "restart-guesses", answers)


def grade(root, device):
    guesses = load_file(root / "restart-guesses.safetensors")
    original = load_file(root / "circuit-decisions.safetensors")
    truth = pack(panels("cpu").truth).flatten(0, 1)
    results = {}
    for seed in SEEDS:
        v = guesses[str(seed)]
        match = torch.equal(v, original[f"clean/16/durable-{seed}"])
        if not match:
            raise RuntimeError("Reloaded predictions differ from original")
        results[str(seed)] = dict(matched=match, count=v.numel(), correct=int((v == truth).sum()))
    print(results)
    dump(root / "restart.json", results)


if __name__ == "__main__":
    stages = {"write": write, "read": read, "grade": grade}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=tuple(stages))
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    stages[args.stage](args.store, args.device)
