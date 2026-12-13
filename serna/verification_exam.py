"""Lock predictions for unseen worlds before the independent grading step."""
from time import monotonic

from safetensors.torch import load_file
import torch

from .circuit_baselines import predict
from .circuit_exam import learner_snapshots
from .circuit_panels import pack, panels
from .learning_curve import save_new
from .subconscious import effect, features, Subconscious
from .subconscious_sleep import SEEDS, writer
from .verification import select_memory
from .verification_cases import arguments, load_verifier, propose
from .verification_feedback import ARMS


@torch.no_grad()
def guarded(model, judge, x, y, q, gen):
    """Run both rollbacks and an equally frequent random veto without grading."""
    basis = features(x)
    outcomes = effect(x, y)
    prior = model.empty(len(x), x.size(-1), basis.size(-1))
    random = prior
    history = []
    def answer(matrix):
        return pack(predict(matrix, q)).to(torch.int16).cpu()
    for i in range(0, 16, 4):
        a, b = basis[:, i:i+4], outcomes[:, i:i+4]
        candidate, observed, _ = propose(model, prior, a, b)
        review = judge.review(observed)
        history.append((answer(prior.fast), answer(candidate.fast),
                        review.accept.cpu(), review.reject.cpu()))
        prior = select_memory(prior, candidate, review.accept)
        other = random
        for cue, outcome in zip(a.unbind(1), b.unbind(1), strict=True):
            other, decision = model.observe(other, cue, outcome)
        other = model.consolidate(other, decision)
        shuffled = review.accept[torch.randperm(len(x), generator=gen, device=x.device)]
        random = select_memory(random, other, shuffled)
    result = {"gated": answer(prior.fast), "slow_gated": answer(prior.slow),
              "random": answer(random.fast)}
    for field, values in zip(("prior", "candidate", "accept", "reject"), zip(*history), strict=True):
        result["audit/"+field] = torch.stack(values, 1)
    return result


@torch.inference_mode()
def exam(args):
    start = monotonic()
    judge = load_verifier(args.store, args.device)
    panel = panels(args.device, offset=3000, variable=True)
    x = panel.x.flatten(0, 1)[:, :16]
    q = panel.q.flatten(0, 1)
    clean = panel.y.flatten(0, 1)[:, :16]
    burst = clean.clone()
    gen = torch.Generator(device=x.device).manual_seed(9034117)
    flips = torch.rand(burst[:, 8:12].shape, generator=gen, device=x.device) < .25
    burst[:, 8:12] *= 1. - 2.*flips
    sets = dict(clean=clean, noisy=panel.noisy.flatten(0, 1)[:, :16],
                drift=panel.drift.flatten(0, 1), burst=burst)
    saved = {}
    for seed in SEEDS:
        models = {"original": writer(args.source, seed, 1000, args.device)}
        for name in ARMS:
            model = Subconscious().to(args.device)
            model.load_state_dict(load_file(args.store/f"{name}-{seed}.safetensors"))
            models[name] = model.eval().requires_grad_(False)
        for name, y in sets.items():
            prefix = f"{name}/{seed}/"
            chunks = [guarded(models["original"], judge, a, b, c, gen)
                      for a, b, c in zip(x.split(192), y.split(192), q.split(192), strict=True)]
            for k in chunks[0]:
                saved[prefix+k] = torch.cat([r[k] for r in chunks])
            for arm, model in models.items():
                fast, slow = learner_snapshots(model, x, y, (16,))[16]
                if not (fast.isfinite().all() and slow.isfinite().all()):
                    raise RuntimeError("Invalid trial")
                saved[prefix+arm] = pack(predict(fast, q)).short().cpu()
                if arm == "original":
                    saved[prefix+"slow"] = pack(predict(slow, q)).short().cpu()
            print(name, seed, "locked", round(monotonic()-start, 1), "seconds", flush=True)
    save_new(args.store, "native-decisions", saved)


if __name__ == "__main__":
    exam(arguments())
