"""A prediction made before feedback, and reliability learned from graded attempts."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class Attempt:
    ticket: int
    domain: str
    key: str
    answer: int
    confidence: float
    margin: float
    entropy: float
    reliability: float
    seek_feedback: bool


@dataclass(frozen=True)
class Mark:
    attempt: Attempt
    target: int
    correct: bool
    surprise: float
    error: float
    source: str


class GradeBook:
    """Single learner. Only a trusted application-side checker can resolve an attempt.

    No self-generated answer is evidence. Reliability is a smoothed hit rate
    within a domain and raw confidence bin, counted once per distinct problem.
    """
    def __init__(self, checker):
        self.checker = checker
        self.pending = {}
        self._bins = {}
        self._seen = set()
        self._next = 0
        self._marks = {}

    @staticmethod
    def _bin(domain, probability):
        return domain, min(4, int(probability*5))

    def predict(self, domain, key, logits):
        if (not domain or not key or logits.ndim != 1 or logits.numel() < 2 or
                not logits.is_floating_point() or not logits.isfinite().all()):
            raise ValueError("Need a question ID, domain and finite pre-feedback logits")
        p = logits.detach().to("cpu", torch.float64).softmax(0)
        top, indices = p.topk(2)
        confidence, margin = float(top[0]), float(top[0]-top[1])
        entropy = float(-torch.special.xlogy(p, p).sum()) / math.log(len(p))
        hits, n = self._bins.get(self._bin(domain, confidence), (0, 0))
        reliability = (hits + 1)/(n + 2)
        self._next += 1
        result = Attempt(self._next, domain, key, int(indices[0]), confidence, margin,
                         entropy, reliability, confidence < .75 or margin < .3 or reliability < .7)
        self.pending[result.ticket] = result, p
        return result

    def resolve(self, ticket, feedback):
        """checker(attempt, feedback) returns (verified integer target, source) or None."""
        if type(ticket) is not int or ticket not in self.pending:
            raise ValueError("Missing or already graded ticket")
        attempt, p = self.pending[ticket]
        verified = self.checker(attempt, feedback)
        if verified is None:
            raise ValueError("Unsupported or contradictory correction")
        target, source = verified
        if type(target) is not int or not 0 <= target < len(p) or not source:
            raise ValueError("Invalid grade")
        ok = attempt.answer == target
        mark = Mark(attempt, target, ok, 1.-float(p[target]), float(ok)-attempt.confidence, source)
        del self.pending[ticket]
        self._marks[ticket] = mark
        key = (attempt.domain, attempt.key)
        if key not in self._seen:
            bucket = self._bin(attempt.domain, attempt.confidence)
            count, n = self._bins.get(bucket, (0, 0))
            self._bins[bucket] = count + int(ok), n+1
            self._seen.add(key)
        return mark

    def clear_pending(self):
        """Forget unresolved experiences while retaining domain calibration."""
        self.pending.clear()
        self._marks.clear()

    def consume(self, mark):
        if self._marks.get(mark.attempt.ticket) is not mark:
            raise ValueError("Unverified or previously consumed feedback")
        del self._marks[mark.attempt.ticket]
