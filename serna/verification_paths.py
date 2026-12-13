"""Supplementary 32-example, long-horizon comparison on the same new worlds."""
import torch
from safetensors.torch import load_file

from .circuit_exam import trajectory, learner_snapshots
from .circuit_panels import HORIZONS, panels
from .circuit_score import summarize, bootstrap
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import features, effect, Subconscious
from .subconscious_sleep import SEEDS, writer
from .verification import select_memory
from .verification_cases import arguments, load_verifier, propose
from .verification_feedback import ARMS


@torch.inference_mode()
def verified_matrices(model, verifier, x, y):
    active, slow = [], []
    for a, b in zip(x.split(192), y.split(192), strict=True):
        cues, changes = features(a), effect(a, b)
        prior = model.empty(len(a), a.size(-1), cues.size(-1))
        for cue, target in zip(cues.split(4, 1), changes.split(4, 1), strict=True):
            candidate, observed, _ = propose(model, prior, cue, target)
            prior = select_memory(prior, candidate, verifier.review(observed).accept)
        active.append(prior.fast)
        slow.append(prior.slow)
    return torch.cat(active), torch.cat(slow)


@torch.inference_mode()
def run(args):
    judge = load_verifier(args.store, args.device)
    panel = panels(args.device, offset=3000, variable=True)
    x, y = panel.x.flatten(0, 1), panel.y.flatten(0, 1)
    saved = {}
    for seed in SEEDS:
        def record(name, matrix):
            saved[f"{name}/{seed}"] = trajectory(panel, matrices=matrix).short().cpu()
        original = writer(args.source, seed, 1000, args.device)
        fast, slow = verified_matrices(original, judge, x, y)
        record("gated", fast)
        record("slow_gated", slow)
        for name in ("original", *ARMS):
            model = original
            if name != "original":
                model = Subconscious().to(args.device)
                model.load_state_dict(load_file(args.store/f"{name}-{seed}.safetensors"))
                model.eval().requires_grad_(False)
            fast, slow = learner_snapshots(model, x, y, (32,))[32]
            record(name, fast)
            if name == "original":
                record("slow", slow)
        print("Locked endpoints", seed, flush=True)
    save_new(args.store, "path-decisions", saved)
    report, last = {}, {}
    for arm in ("original", "gated", "slow", "slow_gated", *ARMS):
        correct = torch.stack([saved[f"{arm}/{s}"].long() == panel.ends.cpu() for s in SEEDS])
        accuracy = correct.double().mean((0, 2))
        report[arm] = {str(h): summarize(accuracy[:, j]) for j, h in enumerate(HORIZONS)}
        last[arm] = accuracy[:, -1]
        print(arm, [round(v * 100, 2) for v in accuracy.mean(0).tolist()])
    for a, b in (("gated", "original"), ("feedback", "uniform"), ("feedback", "shuffled")):
        report[f"{a}_minus_{b}_30"] = bootstrap(last[a] - last[b])
    dump(args.store/"verification-paths.json", report)


if __name__ == "__main__":
    run(arguments())
