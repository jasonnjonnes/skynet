"""Online confidence calibration for answers, separate from edit evaluation."""
from dataclasses import dataclass
import math

import torch
from torch.nn.functional import normalize

from .learning_evidence import Attempt, Mark


@dataclass(frozen=True)
class _Forecast:
    attempt: Attempt
    features: torch.Tensor
    activity: torch.Tensor | None
    probability: float


class AnswerMonitor:
    """One calibrator per domain. The caller owns the trusted GradeBook.

    The initial forecast uses the model's answer probability. A small online
    logistic regression learns corrections to its log odds. Only the first
    resolved grade per domain and problem trains the monitor. No task keys
    or target identities are features, and no gradients enter the core.
    """

    def __init__(self):
        self._pending = {}
        self._seen = set()
        self._weights = {}
        self._patterns = {}

    def _regional(self, domain, activity):
        if activity is None:
            return None, (0., 0., 0.)
        if (activity.ndim != 2 or not activity.numel() or
                not activity.is_floating_point() or not activity.isfinite().all()):
            raise ValueError("Expected finite regional activity [regions, inputs]")
        activity = normalize(activity.detach().to("cpu", torch.float64), dim=1)
        # Every region has a separate projection basis. Compare it to its own
        # graded history, then measure agreement between the resulting votes.
        def similarity(success):
            pattern = self._patterns.get((domain, activity.shape, success))
            if pattern is None:
                return activity.new_zeros(len(activity))
            return (activity * normalize(pattern, dim=1)).sum(1)

        hit, miss = similarity(True), similarity(False)
        vote = (hit - miss) * .5
        familiarity = torch.maximum(hit, miss).mean()
        return activity, (float(familiarity), float(vote.mean()), float(vote.std(correction=0)))

    def _probability(self, attempt, features):
        # Finite log odds leave room to correct a saturated softmax.
        p = min(.999, max(1e-8, attempt.confidence))
        weights = self._weights.get(attempt.domain)
        if weights is None:
            return p
        return float((weights.dot(features) + math.log(p/(1-p))).sigmoid())

    def _forecast(self, attempt, activity, previous):
        stability = 0.
        if previous is not None:
            previous = previous.detach().to("cpu", torch.float64)
            if (previous.ndim != 1 or len(previous) < 2 or not 0 <= attempt.answer < len(previous)
                    or not (previous >= 0).all() or abs(float(previous.sum()) - 1.) > 1e-5):
                raise ValueError("Expected probabilities from the previous reasoning step")
            values, indices = previous.topk(2)
            # Signed margin for the *current* answer in the previous iteration.
            rival = values[1] if int(indices[0]) == attempt.answer else values[0]
            stability = float(previous[attempt.answer] - rival)
        activity, regional = self._regional(attempt.domain, activity)
        x = torch.tensor([1., 2*attempt.confidence-1, attempt.margin, 1.-attempt.entropy,
                          2*attempt.reliability-1, stability, *regional],
                         dtype=torch.float64, device="cpu")
        if not x.isfinite().all():
            raise ValueError("Invalid answer features")
        return _Forecast(attempt, x, activity, self._probability(attempt, x))

    def estimate(self, attempt: Attempt, activity=None, previous=None) -> float:
        """Read-only probe. No ticket is opened or changed."""
        return self._forecast(attempt, activity, previous).probability

    def predict(self, attempt: Attempt, activity=None, previous=None) -> float:
        if attempt.ticket in self._pending:
            raise ValueError("An answer forecast is already pending for this ticket")
        forecast = self._forecast(attempt, activity, previous)
        self._pending[attempt.ticket] = forecast
        return forecast.probability

    def resolve(self, mark: Mark) -> float:
        """Pass only marks returned by GradeBook.resolve after external checking."""
        a = mark.attempt
        forecast = self._pending.get(a.ticket)
        if (forecast is None or forecast.attempt is not a or not mark.source
                or mark.correct is not (mark.target == a.answer)):
            raise ValueError("Missing forecast or inconsistent grade")
        del self._pending[a.ticket]
        key = (a.domain, a.key)
        if key not in self._seen:
            self._seen.add(key)
            x = forecast.features
            # Fit on the frozen features with current weights, even if many
            # grades arrive at once. The returned surprise stays as forecast.
            residual = float(mark.correct) - self._probability(a, x)
            self._weights[a.domain] = self._weights.get(a.domain, 0.) + .35*residual*x/x.norm()
            if forecast.activity is not None:
                pattern = (a.domain, forecast.activity.shape, mark.correct)
                self._patterns[pattern] = self._patterns.get(pattern, 0.) + forecast.activity
        return float(mark.correct) - forecast.probability

    def clear_pending(self):
        """Discard unanswered tickets while retaining calibration and graded patterns."""
        self._pending.clear()
