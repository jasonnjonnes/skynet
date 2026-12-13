"""Train paired circuit writers on final probe loss and delayed edit credit."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from .circuit_experience import ResponseMonitor, attenuate
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import Synapses
from .subconscious_sleep import SEEDS, writer
from .verification_cases import observed_score, practice


MODES = ("delayed", "shuffled")
KEY = 93_700_000
BATCH = 16


def _advance(model, prior, cues, outcomes, rate):
    """Same four observations and consolidation as the provisional world policy."""
    state = prior
    estimates = []
    for cue, target in zip(cues.unbind(1), outcomes.unbind(1), strict=True):
        state, decision = model(state, cue, target)
        estimates.append(decision.expected_gain)
    candidate = model.consolidate(state, decision)
    return attenuate(prior, candidate, rate), torch.stack(estimates).mean((0, 2))


def _score(state, queries, answers):
    fast = observed_score(state.fast, queries, answers).mean(1)
    slow = observed_score(state.slow, queries, answers).mean(1)
    return .6 * fast + .4 * slow


@torch.no_grad()
def _without_each(model, history, queries, answers):
    """Skip each entire transaction, including its traces and writer history.

    For efficiency, batch the suffix replays for all earlier omissions. Append
    the actual pre-edit state for the newly omitted block at each boundary.
    Later answers, cues and rates remain those of the observed trajectory.
    """
    alternatives = history[0][0]
    for count, (prior, cues, outcomes, rate) in enumerate(history[1:], 1):
        repeated = (v.repeat(count, 1, 1) for v in (cues, outcomes, rate))
        advanced, _ = _advance(model, alternatives, *repeated)
        alternatives = Synapses(*(torch.cat((a, b)) for a, b in
                                  zip(advanced.tensors(), prior.tensors(), strict=True)))
    n = len(history)
    return _score(alternatives, queries.repeat(n, 1, 1),
                  answers.repeat(n, 1, 1)).view(n, len(queries))


def trial(model, blocks, mode):
    """One new batch of independent episodes. Probe answers enter only at sleep."""
    blocks = tuple(blocks)
    if (mode not in MODES or len(blocks) != 4 or len(blocks[0][0]) < 2 or
            any(x.size(1) != 4 or x.shape[:2] != y.shape[:2] for x, y, _, _ in blocks)):
        raise ValueError("Need two or more episodes with four blocks of four observations")
    monitor = ResponseMonitor()
    x, y = blocks[0][:2]
    state = model.empty(len(x), y.size(-1), x.size(-1))
    estimates, history = [], []
    for cues, outcomes, _, _ in blocks:
        rate = monitor.rate(state, cues, outcomes)
        history.append((state.detached(), cues, outcomes, rate))
        state, prediction = _advance(model, state, cues, outcomes, rate)
        estimates.append(prediction)
    # In a changing world, credit is determined by the final rule only.
    queries, answers = blocks[-1][2:]
    actual = _score(state, queries, answers)
    credit = actual.detach()[None] - _without_each(model, history, queries, answers)
    # Keep each transaction's distribution across episodes. No episode in
    # the control receives its own critic target, even in a two-row batch.
    assigned = credit if mode == "delayed" else credit.roll(1, dims=1)
    critic = F.mse_loss(torch.stack(estimates), (6 * assigned).tanh())
    loss = -actual.mean() + .1 * critic
    return loss, credit, actual.detach(), critic.detach()


def run(args):
    if args.steps < 1:
        raise ValueError("Need a positive number of paired updates")
    root = args.store
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "circuit-sleep.json"
    paths = [root / f"{mode}-{seed}.safetensors" for seed in SEEDS for mode in MODES]
    for path in [report_path, *paths]:
        if path.exists():
            raise FileExistsError(path)
    start = monotonic()
    report = dict(steps=args.steps, batch=BATCH, first_key=KEY, seeds=SEEDS, results={})
    for seed in SEEDS:
        original = writer(args.source, seed, 1000, args.device)
        models = {m: deepcopy(original).train().requires_grad_(True) for m in MODES}
        optimizers = {m: torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.001)
                      for m, net in models.items()}
        records = {m: [] for m in MODES}
        for i in range(args.steps):
            # Both models receive these exact tensors. No world test cases enter here.
            key = KEY + 100 * i + seed
            bits = (7, 8, 10, 12)[(i // 4) % 4]
            blocks = tuple(practice(key, BATCH, bits, args.device, i % 4))
            for mode, net in models.items():
                opt = optimizers[mode]
                opt.zero_grad(set_to_none=True)
                loss, credit, scores, critic = trial(net, blocks, mode)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
                opt.step()
                records[mode].append((credit, scores, critic))
        results = {}
        for mode, net in models.items():
            credit, scores, critic = map(torch.stack, zip(*records[mode]))
            weights = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in weights.values()):
                raise FloatingPointError("Invalid trained circuit writer")
            save_new(root, f"{mode}-{seed}", weights)
            results[mode] = dict(transactions=credit.numel(), beneficial=int((credit > 0).sum()),
                                 harmful=int((credit < 0).sum()), mean_credit=float(credit.mean()),
                                 final_log_score=float(scores.mean()), critic_mse=float(critic.mean()))
            print(seed, mode, results[mode], round(monotonic() - start, 1), "s", flush=True)
        report["results"][seed] = results
    dump(report_path, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=32)
    torch.set_num_threads(3)
    run(parser.parse_args())
