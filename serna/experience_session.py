"""Answer monitoring and provisional regional plasticity with delayed writer credit."""
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace

import torch

from .custom import REGIONS
from .development import REVIEW_WINDOW, assess
from .metacognition import AnswerMonitor
from .plastic_hierarchy import PlasticSession, REGIONAL_RATE
from .subconscious_regional import adjudicate, propose
from .experience_sleep import Episode, evaluate_window, train_writer, window_evidence


MODES = ("immediate", "accumulate", "provisional")


@dataclass(frozen=True)
class Forecast:
    probability: float
    eligibility: torch.Tensor


def feedback_strength(mark, signal):
    """Confirmations rehearse an association. Corrections teach the verified target.

    The signed signal describes the *answer*. Reversing a corrective edit when
    the answer was wrong would punish the very action intended to fix it.
    """
    if not -1 <= signal <= 1 or (signal < 0 if mark.correct else signal > 0):
        raise ValueError("Inconsistent answer signal")
    if mark.correct:
        return .15 + .45 * signal
    return .35 + .35 * mark.surprise - .30 * signal


class ExperienceSession(PlasticSession):
    """A single practice branch. No edit can directly modify the source model.

    Sleep uses external, practice-only checks. The caller retains independent
    final exams for promotion. Repeated practice counts once per problem.
    """
    def __init__(self, system, checker, space, domain, library=None, *,
                 mode="provisional", writer=None, monitor=None):
        if mode not in MODES:
            raise ValueError("Unknown update policy")
        self.mode = mode
        self.monitor = AnswerMonitor() if monitor is None else monitor
        # Calibration and the session-local writer survive context resets.
        self._sleep_keys = set()
        # Keep the model, bridge and verifier shared but the writer session-local.
        super().__init__(copy(system), checker, space, domain, library)
        if writer is not None:
            local = deepcopy(system.optimizer)
            local.load_state_dict(writer.state_dict())
            if not all(torch.isfinite(p).all() for p in local.parameters()):
                raise ValueError("Invalid sleep writer")
            self.system.optimizer = local.eval().requires_grad_(False)

    def reset(self):
        super().reset()
        self.monitor.clear_pending()
        self._forecasts = {}
        self._prior_keys = set()
        self.window = []
        self._clear_review()

    def _clear_review(self):
        self._reference = None
        self._evidence = []
        self._starts = []
        self._prior_losses = set()

    @torch.no_grad()
    def predict(self, key, logits, *, activity, previous=None):
        """Lock the distribution, confidence and group activity before feedback."""
        shape = (len(REGIONS), self.system.bridge.inputs)
        if (activity.shape != shape or not activity.is_floating_point()
                or not torch.isfinite(activity).all() or
                previous is not None and previous.shape != logits.shape):
            raise ValueError("Need matching answer activity and prior probabilities")
        if any(a.key == key for a, _ in self.book.pending.values()):
            raise ValueError("An answer for this problem is already pending")
        attempt = super().predict(key, logits)
        try:
            probability = self.monitor.predict(attempt, activity, previous)
        except Exception:
            del self.book.pending[attempt.ticket]
            raise
        magnitude = activity.detach().to(self.active.fast).abs()
        # A small floor keeps unobserved groups available for new associations.
        eligibility = .25 + .75 * magnitude / magnitude.amax(-1, keepdim=True).clamp_min(1e-8)
        self._forecasts[attempt.ticket] = Forecast(probability, eligibility[:, None, :])
        return attempt

    def confidence(self, ticket):
        return self._forecasts[ticket].probability

    @torch.no_grad()
    def correct(self, ticket, feedback, lesson):
        """Grade once. The native edit vote remains observable in all three modes."""
        self._open()
        mark = self.book.resolve(ticket, feedback)
        forecast = self._forecasts.pop(ticket)
        signal = self.monitor.resolve(mark)
        self.book.consume(mark)
        old = self.active
        rate = old.fast.new_tensor([REGIONAL_RATE[r] for r in REGIONS])[:, None, None]
        if self.mode == "provisional":
            rate = rate * forecast.eligibility * feedback_strength(mark, signal)
        else:
            # Exactly the original hierarchy's update envelope in both controls.
            rate = rate * (.25 + .50*mark.surprise + .25*abs(mark.error))
        trace = []
        candidate, evidence = propose(self.system, lesson(mark, feedback), old,
                                      rates=rate, trace=trace)
        if not all(torch.isfinite(t).all() for t in candidate.tensors()):
            raise FloatingPointError("Nonfinite writer state isolated")
        selected, review = adjudicate(self.system, old, candidate, evidence)
        used = self.mode != "immediate" or bool(review.accept.item())
        if not self.window:
            self._prior_keys = self.learned.copy()
        self.window.append(Episode(ticket, mark.attempt.key, forecast.probability,
                                   signal, old, tuple(trace), rate, used))
        self._presented.add(mark.attempt.key)
        self.tentative = None
        self.active = candidate if used else selected
        if used:
            self.learned.add(mark.attempt.key)
        return mark, review

    def sleep(self, probes, *, adapt=True, lr=.0007):
        """Evaluate every edit after subsequent practice. Pending tickets can wait."""
        self._open()
        if not self.window:
            raise ValueError("No new experiences to review")
        if set(probes.keys) & (self._presented | {a.key for a, _ in self.book.pending.values()}):
            raise ValueError("Sleep checks must be separate from live questions")
        writer = self.system.optimizer
        provisional = self.mode == "provisional"
        # Writers are trained by copy and states are replaced on each write.
        # Keep the original branch alive until we can judge delayed effects.
        start = (self.window[0].prior, self._prior_keys, writer)
        reference = self._reference if self._reference is not None else start[0]
        report = evaluate_window(writer, self.window, self.active, probes,
                                 reference=reference if provisional else None)
        if adapt:
            writer, report["training"] = train_writer(writer, self.window, probes,
                                                      report["credits"], lr)
        isolate = False
        if provisional:
            evidence = window_evidence(report["reference"], self._prior_losses)
            self._evidence = [*self._evidence, evidence][-REVIEW_WINDOW:]
            self._starts = [*self._starts, start][-REVIEW_WINDOW:]
            self._prior_losses = set(report["reference"]["lost"])
            review = assess(self._evidence)
            report["evidence"] = asdict(evidence)
            report["development"] = asdict(review)
            isolate = review.status == "isolate"
            if isolate:
                # Preserve the work preceding the sustained decline. Restore
                # the writer as well as its active memories and lesson keys.
                self.active, learned, writer = self._starts[0]
                self.learned = learned.copy()
                self._clear_review()
            else:
                self._reference = reference
        self.system.optimizer = writer
        self._sleep_keys.update(probes.keys)
        self.window.clear()
        report["isolated"] = isolate
        return report

    def _compare(self, kind, examine, candidate, patch=None):
        if self.window:
            raise RuntimeError("Review pending experiences before promotion")

        def independent(memory):
            results = examine(memory)
            pending = {a.key for a, _ in self.book.pending.values()}
            if (self._sleep_keys | pending).intersection(results):
                raise ValueError("Writer training checks cannot certify promotion")
            return results

        verdict = super()._compare(kind, independent, candidate, patch)
        if self.mode == "provisional":
            review = assess(self._evidence)
            if not review.approved:
                return replace(verdict, approved=False, reasons=verdict.reasons + review.reasons)
        return verdict
