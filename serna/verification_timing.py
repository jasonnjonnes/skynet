"""Exploratory follow-up with a different corruption clock and fresh worlds."""
from safetensors.torch import load_file
import torch

from .circuit_baselines import predict
from .circuit_exam import learner_snapshots
from .circuit_panels import pack, panels
from .circuit_score import bootstrap
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import Subconscious
from .subconscious_sleep import SEEDS, writer
from .verification_cases import arguments, load_verifier
from .verification_exam import guarded


@torch.inference_mode()
def run(args):
    judge = load_verifier(args.store, args.device)
    panel = panels(args.device, worlds=12, offset=6000)
    x = panel.x.flatten(0, 1)[:, :16]
    clean = panel.y.flatten(0, 1)[:, :16]
    q = panel.q.flatten(0, 1)
    gen = torch.Generator(device=x.device).manual_seed(774158)
    fixed = lambda start: torch.full((len(x),), start, device=x.device)
    clocks = {"clean": None, "earlier": fixed(4), "usual": fixed(8), "later": fixed(12),
              "random": torch.randint(13, (len(x),), generator=gen, device=x.device)}
    # Use exactly the same number and pattern of wrong bits, shifted in time.
    flips = torch.rand((len(x), 4, x.size(-1)), generator=gen, device=x.device) < .25
    saved = {}
    for condition, start in clocks.items():
        y = clean.clone()
        if start is not None:
            y[torch.arange(len(x), device=x.device)[:,None],
              start[:,None] + torch.arange(4, device=x.device)] *= 1. - 2.*flips
        for seed in SEEDS:
            original = writer(args.source, seed, 1000, args.device)
            replayed = Subconscious().to(args.device).eval()
            replayed.load_state_dict(load_file(args.store/f"feedback-{seed}.safetensors"))
            for source, model in (("original", original), ("feedback", replayed)):
                key = f"{condition}/{source}/{seed}"
                fast, _ = learner_snapshots(model, x, y, (16,))[16]
                saved[key] = pack(predict(fast, q)).short().cpu()
                rows = [guarded(model, judge, a, b, c, gen)["gated"]
                        for a,b,c in zip(x.split(192), y.split(192), q.split(192), strict=True)]
                saved[key+"/verified"] = torch.cat(rows)
        print(condition, "locked", flush=True)
    save_new(args.store, "timing-decisions", saved)
    results = {}
    target = pack(panel.truth).cpu()
    for condition in clocks:
        results[condition] = {}
        for source in ("original", "feedback"):
            def accuracy(suffix):
                choices = torch.stack([saved[f"{condition}/{source}/{s}"+suffix] for s in SEEDS])
                return (choices.view(len(SEEDS), *target.shape) == target).double().mean((0, 2, 3))
            off, on = accuracy(""), accuracy("/verified")
            results[condition][source] = dict(off=float(off.mean()), on=float(on.mean()),
                                               **bootstrap(on-off))
            print(condition, source, *(round(float(x.mean())*100, 2) for x in (off, on, on-off)))
    dump(args.store/"verification-timing.json", results)


if __name__ == "__main__":
    run(arguments())
