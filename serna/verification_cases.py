"""Generate independent behavioral labels and fit the native verifier."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .learning_curve import save_new
from .plastic_lessons import lesson
from .retention_probe import dump
from .subconscious import features, effect, forecast
from .subconscious_sleep import SEEDS, writer
from .verification import EditVerifier, evidence


def observed_score(matrix, cues, outcomes):
    return F.logsigmoid(outcomes * forecast(matrix, cues)).mean(-1)


def propose(model, prior, cues, outcomes):
    """No future examples or targets are available to either network here."""
    state = prior
    decisions = []
    for cue, outcome in zip(cues.unbind(1), outcomes.unbind(1), strict=True):
        state, decision = model(state, cue, outcome)
        decisions.append(decision)
    state = model.consolidate(state, decisions[-1])
    with torch.no_grad():
        x = evidence(prior, state, *(observed_score(w, cues, outcomes)
                                     for w in (prior.fast, state.fast, prior.slow, state.slow)))
    return state, x, decisions


def practice(key, batch, bits, device, kind):
    """Four blocks, independent probes. No future rule enters a pre-switch label."""
    options = dict(seed=key, batch=batch, bits=bits, steps=16, probes=40, device=device)
    data = lesson(**options, noise=.05 if kind == 1 else 0., drift=kind == 2)
    if kind == 3:
        # A transient burst of corruption, followed by valid reports.
        gen = torch.Generator(device=device).manual_seed(key+97825)
        flips = torch.rand(batch, 4, bits, device=device, generator=gen) < .25
        data["y"][:, 8:12] *= 1. - 2.*flips
    old_answer = lesson(**options)["answer"] if kind == 2 else data["answer"]
    support = features(data["x"])
    outcomes = effect(data["x"], data["y"])
    query = features(data["query"])
    old = effect(data["query"], old_answer)
    new = effect(data["query"], data["answer"])
    for i in range(0, 16, 4):
        yield support[:, i:i+4], outcomes[:, i:i+4], query, old if i < 8 else new


def labels(prior, proposed, q, y):
    # Split the hidden query configurations by one input condition. Use an
    # independent group to test how well the improvement carries over.
    side = q[:, :, 1] > 0
    def average(values, mask):
        return (values * mask).sum(1) / mask.sum(1).clamp_min(1)
    delta = observed_score(proposed.fast, q, y) - observed_score(prior.fast, q, y)
    slow = observed_score(proposed.slow, q, y) - observed_score(prior.slow, q, y)
    def exact(w):
        return ((forecast(w, q) > 0) == (y > 0)).all(-1)
    old, new = exact(prior.fast), exact(proposed.fast)
    loss = (old & ~new).float().mean(1)
    return torch.stack((average(delta, side) > 0, loss > .05,
                        average(delta, ~side) > 0, slow.mean(1) > 0), -1).float()


@torch.no_grad()
def collect(models, device, split, batches):
    rows = []
    for i in range(batches):
        model = models[i % len(models)]
        bits = (7, 8, 10, 12)[(i//4) % 4]
        prior = None
        for a, b, q, target in practice(split+i, 160, bits, device, i % 4):
            if prior is None:
                prior = model.empty(len(a), bits, a.size(-1))
            proposal, x, _ = propose(model, prior, a, b)
            rows.append((x, labels(prior, proposal, q, target)))
            prior = proposal
    return tuple(torch.cat(items) for items in zip(*rows))


@torch.no_grad()
def validate(net, x, y):
    p = net(x).sigmoid()
    return dict(n=len(x), prevalence=y.mean(0).tolist(), brier=((p-y)**2).mean(0).tolist(),
                constant_brier=y.var(0, correction=0).tolist(),
                accuracy=((p > .5) == (y > .5)).float().mean(0).tolist())


def fit(args):
    torch.manual_seed(541401)
    device = args.device
    speech = load_file(args.store/"speech.safetensors", device=device)
    models = [writer(args.source, s, 1000, device) for s in SEEDS]
    train, targets = collect(models, device, 77000000, 48)
    val, gold = collect(models, device, 78000000, 16)
    net = EditVerifier().to(device)
    speech_x, speech_y = speech["train_x"], speech["train_y"]
    mixed = torch.cat((train, speech_x.repeat(10, 1)))
    net.center.copy_(mixed.mean(0))
    net.scale.copy_(mixed.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    print("Training", sum(p.numel() for p in net.parameters()), "parameters",
          len(train), "circuit proposals", len(speech_x), "speech proposals", flush=True)
    for step in range(800):
        idx = torch.randint(len(train), (256,), device=device)
        ids = torch.randint(len(speech_x), (24,), device=device)
        x = torch.cat((train[idx], speech_x[ids]))
        y = torch.cat((targets[idx], speech_y[ids]))
        loss = F.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
    net.eval().requires_grad_(False)
    # Select a cut on validation examples only. Favor retaining good edits and
    # discourage sacrificing previously correct answers. Freeze before testing.
    value = net.utility(gold) - .5
    predictions = net.utility(net(val).sigmoid())
    thresholds = torch.linspace(.35, .70, 36, device=device)
    rewards = ((predictions[:,None] >= thresholds) * value[:,None]).mean(0)
    net.threshold.copy_(thresholds[rewards.argmax()])
    net.ready.fill_(True)
    report = dict(threshold=float(net.threshold), structured=validate(net,val,gold),
                  speech=validate(net,speech["val_x"],speech["val_y"]))
    print(report, flush=True)
    save_new(args.store, "verifier", {k:v.cpu() for k,v in net.state_dict().items()})
    dump(args.store/"calibration.json", report)


def load_verifier(root, device):
    net = EditVerifier().to(device)
    net.load_state_dict(load_file(root/"verifier.safetensors", device=device))
    if not bool(net.ready):
        raise ValueError("Need a trained verifier")
    return net.eval().requires_grad_(False)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    torch.set_num_threads(3)
    return p.parse_args()


if __name__ == "__main__":
    fit(arguments())
