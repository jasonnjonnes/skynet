"""Batched answer monitoring, checked experiences and provisional circuit edits."""
from dataclasses import replace

import torch

from .subconscious import effect, features, forecast
from .verification import select_memory
from .verification_cases import propose


class ResponseMonitor:
    """Independent per-button calibration. Each device supplies one binary answer.

    Binning and scoring are vectorized because a world exam makes millions of
    predictions. No calibration counts move between buttons, worlds or arms.
    """
    def __init__(self, calibrator=None):
        self.hits = self.counts = None
        self.metrics = []
        self.calibrator = calibrator

    @torch.no_grad()
    def predict(self, state, cues):
        # All four guesses are sealed together, before any observation arrives.
        fast = forecast(state.fast, cues)
        slow = forecast(state.slow, cues)
        raw = fast.abs().sigmoid()
        agree = (fast > 0) == (slow > 0)
        bucket = ((raw-.5)*8).long().clamp(0, 3) + 4 * agree.long()
        if self.hits is None:
            self.hits = raw.new_zeros(len(raw), 8)
            self.counts = torch.zeros_like(self.hits)
        rows = torch.arange(len(raw), device=raw.device)[:, None, None]
        # Four pseudo-observations at the model's raw probability per bin.
        p = (4*raw + self.hits[rows, bucket]) / (4 + self.counts[rows, bucket])
        if self.calibrator is not None:
            p = self.calibrator(state, fast, slow, p)
        return fast > 0, raw, p, bucket

    @torch.no_grad()
    def rate(self, state, cues, outcomes, *, sealed=None):
        answer, raw, confidence, bucket = self.predict(state, cues) if sealed is None else sealed
        correct = answer.eq(outcomes > 0).float()
        signal = correct - confidence
        self.hits.scatter_add_(1, bucket.flatten(1), correct.flatten(1))
        self.counts.scatter_add_(1, bucket.flatten(1), torch.ones_like(correct.flatten(1)))
        self.metrics.append(torch.stack(((correct-raw).square().mean(), signal.square().mean(),
                                         correct.mean(), confidence.mean())))
        # Each feature is a sensor or a pair of sensors. A repeatable association
        # between a feature and an outcome makes that connection more eligible.
        alignment = (outcomes.mT @ cues).abs() / cues.size(1)
        # Negative errors warrant stronger corrections. The writer still learns
        # the direction from the observed effect, including positive evidence.
        return (.93 - .07*signal.mean(1).unsqueeze(-1)) * (.9 + .1*alignment)


def attenuate(prior, candidate, rate):
    return replace(candidate, fast=torch.lerp(prior.fast, candidate.fast, rate),
                   slow=torch.lerp(prior.slow, candidate.slow, rate))


class FieldTeacher:
    """One independent repeat measurement per four attempted interventions.

    The lab can repeat a support-state experiment. It has no exam transitions,
    button internals, corruption flags or future versions of a drifting rule.
    """
    def __init__(self, verified):
        self._verified = verified
        self._served = set()

    def check(self, block, choice):
        if (block in self._served or not 0 <= block < self._verified.size(1)//4
                or choice.shape != (len(self._verified),) or choice.dtype != torch.long
                or not ((choice >= 0) & (choice < 4)).all()):
            raise ValueError("Invalid or repeated teacher request")
        self._served.add(block)
        rows = torch.arange(len(choice), device=choice.device)
        return self._verified[rows, block*4 + choice]


@torch.no_grad()
def journey(writer, judge, x, observed, mode, *, teacher=None, random_choices=None, calibrator=None):
    """Predict, optionally repeat one experiment, then update. Never accepts exam keys."""
    if (mode not in ("immediate", "accumulate", "provisional") or x.ndim != 3
            or observed.shape != x.shape or x.size(1) != 16):
        raise ValueError("Expected a policy and sixteen observations per button")
    basis = features(x)
    state = writer.empty(len(x), x.size(-1), basis.size(-1))
    monitor = ResponseMonitor(calibrator)
    snapshots, checks, changed, votes = {}, [], [], []
    forecasts = []
    for block in range(4):
        span = slice(4*block, 4*block+4)
        cues = basis[:, span]
        sealed = monitor.predict(state, cues)
        forecasts.append(sealed[:3])
        observed_block = observed[:, span]
        if teacher is not None:
            # Ask about the least certain configuration *before* seeing results.
            choice = (sealed[2].mean(-1).argmin(-1) if random_choices is None
                      else random_choices[:, block])
            verified = teacher.check(block, choice)
            rows = torch.arange(len(choice), device=x.device)
            checks.append(choice)
            changed.append((observed_block[rows, choice] != verified).sum())
            observed_block = observed_block.clone()
            observed_block[rows, choice] = verified
        outcome = effect(x[:, span], observed_block)
        rate = monitor.rate(state, cues, outcome, sealed=sealed)
        candidate, evidence, _ = propose(writer, state, cues, outcome)
        review = judge.review(evidence)
        votes.append(review.accept)
        if mode == "immediate":
            chosen = select_memory(state, candidate, review.accept)
        elif mode == "accumulate":
            chosen = candidate
        else:
            chosen = attenuate(state, candidate, rate)
        if not all(torch.isfinite(v).all() for v in chosen.tensors()):
            raise FloatingPointError("Invalid world update")
        state = chosen
        snapshots[str((block+1)*4)] = state.fast
    snapshots["slow"] = state.reset_to_slow().fast
    return snapshots, dict(calibration=torch.stack(monitor.metrics),
                           forecasts=tuple(torch.cat(v, dim=1) for v in zip(*forecasts)),
                           votes=torch.stack(votes, 1), queries=len(x)*len(checks),
                           corrected_bits=int(torch.stack(changed).sum()) if changed else 0)
