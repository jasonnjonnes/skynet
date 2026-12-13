"""Delayed decisions for paired evaluations of a provisional learner.

Each window compares the candidate with the same reference on matched checks.
Use practice-only data when feeding credit back to a learner. This module has
no authority to edit checkpoints, reset state or select the evaluation panel.
"""
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real
from statistics import fmean

REVIEW_WINDOW = 3


@dataclass(frozen=True)
class Evidence:
    """Signed differences on [-1, 1]. Positive always favors the candidate.

    For example, retention is the change in accuracy on the old task panel
    and compute is the saving at a common budget. Use zero for an unmeasured
    component and document that choice rather than inventing measurements.
    """
    efficiency: float
    transfer: float
    retention: float
    recovery: float
    compute: float

    def __post_init__(self):
        for x in (self.efficiency, self.transfer, self.retention, self.recovery, self.compute):
            if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or abs(x) > 1:
                raise ValueError("Expected finite signed evidence between -1 and 1")

    @property
    def score(self):
        return fsum((.30*self.efficiency, .25*self.transfer, .20*self.retention,
                     .15*self.recovery, .10*self.compute))


@dataclass(frozen=True)
class Assessment:
    status: str
    approved: bool
    score: float
    credit: float
    reasons: tuple[str, ...]


def assess(history, window=REVIEW_WINDOW, *, severe_loss=.10):
    """Review the trailing window, allowing temporary declines.

    The weights, duration and sustained-loss threshold are pilot settings.
    A hold leaves the candidate available for further learning. Isolation
    flags a sustained loss on older abilities even if the aggregate is up.
    Credit is withheld until the whole window is available.
    """
    if (type(window) is not int or window < 2 or isinstance(severe_loss, bool)
            or not isinstance(severe_loss, Real) or not 0 < severe_loss <= 1):
        raise ValueError("Need at least two reviews and a positive loss fraction up to 1")
    rows = tuple(history)[-window:]
    if not all(isinstance(row, Evidence) for row in rows):
        raise TypeError("Expected a sequence of Evidence")
    score = fmean(row.score for row in rows) if rows else 0.
    if len(rows) < window:
        return Assessment("pending", False, score, 0., ("awaiting further evidence",))
    if all(row.retention <= -severe_loss for row in rows):
        return Assessment("isolate", False, score, min(score, fmean(r.retention for r in rows)),
                          ("sustained loss of prior skills",))
    if score <= 0.:
        return Assessment("hold", False, score, score, ("no net benefit",))
    return Assessment("promote", True, score, score, ())
