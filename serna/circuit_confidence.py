"""Fit an answer-confidence head on independent, simulator-checked practice."""
import argparse
from pathlib import Path

import torch
from torch import nn

from .circuit_experience import ResponseMonitor, attenuate
from .learning_curve import save_new
from .plastic_lessons import lesson
from .subconscious import effect, features, forecast
from .subconscious_sleep import SEEDS, writer
from .verification_cases import propose


class ConfidenceHead(nn.Module):
    """Predict reliability of each bit, using only information before feedback."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 1))

    @staticmethod
    def inputs(state, fast, slow, history):
        # One shared head. No world, button, sensor, query or corruption IDs.
        # Evidence concentration distinguishes an always-stable bit from one
        # with a variable response. The first cue is the constant feature.
        frequency = state.evidence[:, :, 0] / state.count.squeeze(-1).clamp_min(1)
        frequency = frequency[:, None].expand_as(fast)
        return torch.stack((fast.tanh(), slow.tanh(), fast.abs().log1p(),
                            slow.abs().log1p(), (fast-slow).abs().log1p(),
                            (fast > 0).eq(slow > 0).float(), frequency,
                            (fast == 0).float(), history), -1)

    def forward(self, state, fast, slow, history):
        return self.net(self.inputs(state, fast, slow, history)).squeeze(-1).sigmoid()


@torch.no_grad()
def practice_batch(model, key, kind, bits, device):
    args = dict(seed=key, batch=32, bits=bits, steps=16, probes=1, device=device)
    data = lesson(**args, noise=.05 if kind == 1 else 0., drift=kind == 2)
    seen = data["y"]
    if kind == 3:
        gen = torch.Generator(device=device).manual_seed(key+93)
        # Randomize the corruption window. No fixed position signals a bad lesson.
        start = torch.randint(13, (32, 1), generator=gen, device=device)
        noise = torch.rand(32, 4, bits, generator=gen, device=device) < .25
        seen[torch.arange(32, device=device)[:, None], start+torch.arange(4, device=device)] *= 1-2*noise
    cues, observed = features(data["x"]), effect(data["x"], seen)
    trusted = effect(data["x"], data["clean"])
    state = model.empty(len(cues), bits, cues.size(-1))
    monitor = ResponseMonitor()
    examples, grades = [], []
    for a, b, truth in zip(cues.split(4, 1), observed.split(4, 1), trusted.split(4, 1)):
        sealed = monitor.predict(state, a)
        examples.append(ConfidenceHead.inputs(state, forecast(state.fast, a),
                                             forecast(state.slow, a), sealed[2]).flatten(0, 2))
        grades.append(sealed[0].eq(truth > 0).float().flatten())
        rate = monitor.rate(state, a, b, sealed=sealed)
        candidate, _, _ = propose(model, state, a, b)
        state = attenuate(state, candidate, rate)
    return torch.cat(examples), torch.cat(grades)


def fit(source, device):
    torch.manual_seed(10297)
    models = [writer(source, s, 1000, device) for s in SEEDS]
    batches = [practice_batch(models[i % 3], 98_015_000+i, i % 4,
                              (7, 8, 10, 12)[(i//4) % 4], device) for i in range(48)]
    x, y = [torch.cat(tensors) for tensors in zip(*batches)]
    head = ConfidenceHead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.01)
    for _ in range(400):
        ix = torch.randint(len(x), (1024,), device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(head.net(x[ix]).flatten(), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head.eval().requires_grad_(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    torch.set_num_threads(3)
    args = p.parse_args()
    net = fit(args.source, args.device)
    save_new(args.store, "confidence", {k:v.cpu() for k,v in net.state_dict().items()})
