"""Learn when to suppress Serena's existing speech feedback at a single handoff.

The frozen model supplies both possible outcomes on the same training prefix.
The gate sees only the carried subconscious and prediction, before any later
tokens. At test time we record its decision before measuring either outcome.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from .custom import Event, SPEECH_FEEDBACK_GAIN
from .event_eval import metrics
from .feedback_summary import paired_range
from .language import _precision


SEEDS = (7, 19, 41)
DOMAINS = ("dialogue", "stories")
GROUP = 8


def feedback(state, strength):
    """Scale only the two feedback vectors, before the native speech attenuation."""
    return replace(state, subconscious=state.subconscious * strength, expected=state.expected * strength)


def features(state):
    return torch.cat((state.subconscious.float(), state.expected.float()), 1)


class SuppressionGate(nn.Module):
    """Regress loss(muted) - loss(on). A positive prediction admits feedback."""

    def __init__(self, x, gain):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0).clamp_min(1e-4))
        self.register_buffer("baseline", gain.mean())
        self.register_buffer("unit", gain.std().clamp_min(1e-6))
        self.head = nn.Sequential(nn.Linear(x.size(1), 8), nn.SiLU(), nn.Linear(8, 1))

    def normalized(self, x):
        return self.head(((x - self.center) / self.scale).clamp(-5, 5)).squeeze(-1)

    def forward(self, x):
        return self.baseline + self.unit * self.normalized(x)


@torch.inference_mode(False)
@torch.enable_grad()
def fit(x, gain, seed):
    """Train only the small CPU head, even inside an inference-mode caller."""
    x, gain = x.clone(), gain.clone()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        gate = SuppressionGate(x, gain)
    target = (gain - gate.baseline) / gate.unit
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.002, weight_decay=.1)
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = (gate.normalized(x) - target).square().mean()
        loss.backward()
        optimizer.step()
    return gate.eval().requires_grad_(False)


@torch.inference_mode()
def measure(model, ids, vocab, gates=()):
    """Return prefix features, signed predictions, and paired per-row NLL/accuracy."""
    device = model.tokens.weight.device
    prefix, predictions, scores = [], [], {}
    for batch in ids.split(GROUP):
        event = torch.full((len(batch),), Event.SPEECH, device=device)
        with _precision(device):
            state = model.observe(batch[:, :64].to(device), event, model.initial_state(len(batch)),
                                  handoff="direct", update_memory=True).state
            x = features(state).cpu()
            prefix.append(x)
            if gates:
                predictions.append(torch.stack([gate(x) for gate in gates]))

            # The first token of event two is input. Score only positions whose
            # next-token distribution can be affected by this handoff.
            continuation = batch[:, 64:128].to(device)
            target = batch[:, 65:129].to(device)
            arms = {"always_on": state, "muted": feedback(state, 0.)}
            if gates:
                arms["fixed_half"] = feedback(state, .5)
                arms["shuffled"] = replace(state, subconscious=state.subconscious.roll(1, 0),
                                           expected=state.expected.roll(1, 0))
            for name, carry in arms.items():
                hidden = model.observe(continuation, event, carry, handoff="auto", update_memory=False).hidden
                scores.setdefault(name, []).append(metrics(model, hidden, target, vocab))
    return (torch.cat(prefix), torch.cat(predictions, 1) if gates else None,
            {k: torch.cat(v).cpu() for k, v in scores.items()})


def _summary(values):
    nll, accuracy = values.double().unbind(-1)
    return dict(nll=float(nll.mean()), accuracy=float(accuracy.mean()), losses=nll.tolist())


def evaluate(predictions, scores):
    """A binary decision selects an exact measured outcome with no extra model pass."""
    on, muted = scores["always_on"], scores["muted"]
    selected = predictions > 0
    gated = torch.where(selected[..., None], on, muted)
    # Shuffle gate decisions, preserving each group's on-rate and the real
    # feedback vectors. The shuffled-feedback arm instead swaps those vectors.
    shuffled = selected.view(len(SEEDS), -1, GROUP).roll(1, 2).reshape_as(selected)
    controls = {**scores, "shuffled_decisions": torch.where(shuffled[..., None], on, muted)}
    delta = {name: paired_range((gated[..., 0].double() - values[..., 0]).tolist(), block=GROUP)
             for name, values in controls.items()}
    heads = [dict(seed=seed, on_rate=float(mask.float().mean()), predicted_gains=pred.tolist(),
                  **_summary(chosen))
             for seed, mask, pred, chosen in zip(SEEDS, selected, predictions, gated, strict=True)]
    return dict(documents=len(on), targets=64 * len(on), heads=heads,
                controls={name: _summary(v.double().mean(0) if v.ndim == 3 else v)
                          for name, v in controls.items()},
                gated=_summary(gated.double().mean(0)), gated_minus_control=delta)


def _windows(ids, per_domain):
    if ids.ndim != 2 or ids.size(1) != 192 or len(ids) % 2:
        raise ValueError("Expected equal dialogue/story halves of the clean event cache")
    n = min(per_domain, len(ids) // 2)
    if not n or n % GROUP:
        raise ValueError("Need complete eight-document groups per domain")
    return torch.cat([half[:n] for half in ids.chunk(2)])


def run_loaded(model, cache, tok, output):
    """Use fixed budgets and three head seeds. Never update or save the base."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("The regional model must be frozen in evaluation mode")
    start = perf_counter()
    train = _windows(cache["train.ids"], 128)
    test = _windows(cache["test.ids"], 64)
    # event_cache already checked full-source overlap. Reject an accidental
    # resubstitution of rows or chunks in the supplied cache too.
    chunks = torch.cat((train, test)).reshape(-1, 64)
    if len(chunks.unique(dim=0)) != len(chunks):
        raise ValueError("Repeated event chunks in gate trial")
    vocab = tok.get_vocab_size()
    print("Measuring paired feedback effects on", len(train), "training windows", flush=True)
    x, _, effects = measure(model, train, vocab)
    gains = effects["muted"][:, 0] - effects["always_on"][:, 0]
    gates = [fit(x, gains, seed) for seed in SEEDS]
    print("Testing frozen gates on", len(test), "held-out windows", flush=True)
    _, predicted, controls = measure(model, test, vocab, gates)
    scores = {}
    for i, name in enumerate(DOMAINS):
        rows = {k: v.chunk(2)[i] for k, v in controls.items()}
        scores[name] = evaluate(predicted.chunk(2, 1)[i], rows)
    report = dict(
        seeds=list(SEEDS), native_speech_gain=SPEECH_FEEDBACK_GAIN,
        features=["subconscious", "expected"], head_parameters=sum(p.numel() for p in gates[0].parameters()),
        training_documents=len(train), training_gains=gains.tolist(), test_documents=len(test),
        hashes={name: hashlib.sha256(ids.numpy().tobytes()).hexdigest()
                for name, ids in (("train", train), ("test", test))},
        decision="Use native feedback when predicted muted NLL minus always-on NLL exceeds zero.",
        comparison="Negative gated-minus-control NLL favors gating. Average seeds before group bootstrap.",
        scores=scores, seconds=perf_counter() - start)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as out:
        out.write(serialized + "\n")
    return report
