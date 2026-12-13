"""Bounded plasticity, with separate evidence requirements for each lifetime."""
from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch

from .core_consolidation import propose_core
from .custom import REGIONS
from .learning_evidence import GradeBook
from .skill_library import SkillLibrary
from .subconscious_regional import adjudicate, propose

# Order follows REGIONS. The monitor and the writer's own region are protected.
REGIONAL_RATE = dict(language=.5, memory=1., reasoning=.8, prediction=.8,
                     subconscious=0., monitor=0.)
SITES = {"memory": ("memory",), "skill": ("language", "reasoning", "prediction"),
         "core": ("language", "memory", "reasoning", "prediction")}


@dataclass(frozen=True)
class Outcome:
    """Evaluator-only before/after scores for one independent problem."""
    key: str
    group: str
    before: bool
    after: bool
    probability: float


@dataclass(frozen=True)
class Verdict:
    approved: bool
    reasons: tuple
    checks: tuple
    version: int | None = None


def decide(kind, learned, results):
    """Explicit minimums for this pilot. No confidence alone can promote a write."""
    if kind not in SITES:
        raise ValueError("Unknown consolidation level")
    checks = tuple(results)
    groups = ("recall", "transfer", "replication", "retention")
    if (len({r.key for r in checks}) != len(checks) or
            any(not r.key or r.group not in groups or type(r.before) is not bool or
                type(r.after) is not bool or not 0 <= r.probability <= 1 for r in checks)):
        raise ValueError("Invalid or duplicate independent check")
    if any((r.key in learned) != (r.group == "recall") for r in checks):
        raise ValueError("A training instance cannot certify transfer or retention")
    problems = []
    if len(learned) < {"memory": 1, "skill": 3, "core": 8}[kind]:
        problems.append("too few independently checked lessons")
    # Only the intended generalization checks and the retention panel can
    # finance a promotion. Repeating training answers cannot buy a core edit.
    evidence = {"memory": {"recall"}, "skill": {"transfer"},
                "core": {"transfer", "replication"}}[kind]
    net = sum(r.after - r.before for r in checks if r.group in evidence or r.group == "retention")
    if net <= 0:
        problems.append("no net gain on promotion checks")
    def passed(group, minimum, confidence):
        rows = [r for r in checks if r.group == group]
        good = [r for r in rows if r.after and r.probability >= confidence]
        if (len(good) < minimum or 4*len(good) < 3*len(rows)
                or not any(not r.before for r in good)):
            problems.append("insufficient "+group+" improvement")
    if kind == "memory":
        passed("recall", 1, .50)
    else:
        passed("transfer", 3, .60)
        if kind == "core":
            passed("replication", 3, .75)
    needed = {"memory": 1, "skill": 2, "core": 4}[kind]
    if sum(r.before for r in checks if r.group == "retention") < needed:
        problems.append("retention baseline too weak")
    return Verdict(not problems, tuple(problems), checks)


def with_weights(state, weights):
    if weights.shape != state.fast.shape:
        raise ValueError("Wrong memory layout")
    slow = weights.to(state.fast).clone()
    return replace(state, slow=slow).reset_to_slow()


class PlasticSession:
    """One live context. Caller supplies the trusted grader and separate exam.

    A session never writes directly to the model's checkpoint. A successful
    core approval applies to this dedicated instance and returns an undo patch.
    """
    def __init__(self, system, checker, space, domain, library=None):
        if (system.model.training or any(p.requires_grad for p in system.model.parameters())
                or system.optimizer is not system.model.native_writer
                or not bool(system.model.verifier.ready)):
            raise ValueError("Need the frozen native writer and verifier")
        self.system = system
        self.domain = domain
        self.book = GradeBook(checker)
        self.library = SkillLibrary(space) if library is None else library
        if not self.library.matches(space):
            raise ValueError("Skill library belongs to another checkpoint or projection")
        self._sealed = False
        self.reset()

    def reset(self):
        self.book.clear_pending()
        self.active = self.system.empty(1)
        self.learned = set()
        self._presented = set()
        self.tentative = None

    def _open(self):
        if self._sealed:
            raise RuntimeError("Start a new session after changing the core")

    def predict(self, key, logits):
        self._open()
        return self.book.predict(self.domain, key, logits)

    @torch.no_grad()
    def remember_briefly(self, reading, token):
        """An observation may affect temporary recall but cannot teach itself."""
        self._open()
        old = self.active
        guess, _ = self.system.learn(old, reading, token)
        rate = old.fast.new_tensor([REGIONAL_RATE[r] for r in REGIONS])[:, None, None]
        self.tentative = replace(old, fast=torch.lerp(old.fast, guess.fast, .05*rate))
        return self.tentative

    @torch.no_grad()
    def correct(self, ticket, feedback, lesson):
        """Resolve the original attempt, then construct the four teaching observations."""
        self._open()
        if type(ticket) is not int or ticket not in self.book.pending:
            raise ValueError("No outstanding attempt for this ticket")
        attempt = self.book.pending[ticket][0]
        if attempt.domain != self.domain or attempt.key in self._presented:
            raise ValueError("Duplicate lesson")
        mark = self.book.resolve(ticket, feedback)
        # Surprise is high after confident mistakes. Low confidence alone
        # cannot silence an externally verified correction.
        strength = .25 + .50*mark.surprise + .25*abs(mark.error)
        rate = self.active.fast.new_tensor([REGIONAL_RATE[r] for r in REGIONS])[:, None, None]
        observations = lesson(mark, feedback)
        old = self.active
        candidate, x = propose(self.system, observations, old, rates=rate * strength)
        chosen, vote = adjudicate(self.system, old, candidate, x)
        self.book.consume(mark)
        self._presented.add(mark.attempt.key)
        self.tentative = None
        self.active = chosen
        if vote.accept.item():
            self.learned.add(mark.attempt.key)
        return mark, vote

    def snapshot(self, kind):
        """A candidate retrieved after clearing all fast weights and traces."""
        self._open()
        if kind not in SITES:
            raise ValueError("Unknown weight level")
        w = self.active.slow
        sites = w.new_tensor([r in SITES[kind] for r in REGIONS])[:, None, None]
        return with_weights(self.active, w * sites)

    def recall(self, key):
        self._open()
        self.reset()
        retrieved = []
        for kind in ("memory", "skill"):
            entry = self.library.recall(kind, key)
            if entry is not None:
                w = self.active.slow
                mask = w.new_tensor([r in SITES[kind] for r in REGIONS])[:, None, None]
                self.active = with_weights(self.active, w + mask * entry.weights.to(w))
                retrieved.append((kind, entry.name, entry.version))
        return retrieved

    @torch.no_grad()
    def promote(self, kind, name, key, examine):
        """examine(memory) scores a clean session and returns a map of case outcomes."""
        self._open()
        if kind not in ("memory", "skill"):
            raise ValueError("Use integrate() to evaluate permanent edits")
        candidate = self.snapshot(kind)
        verdict = self._compare(kind, examine, candidate)
        if verdict.approved:
            version = self.library.store(kind, name, key, candidate.slow)
            return replace(verdict, version=version)
        return verdict

    @torch.no_grad()
    def integrate(self, examine, *, regions=("reasoning", "prediction"), commit=False, mode="individual"):
        """Evaluate actual core weights with no adapter present on either branch."""
        self._open()
        if mode == "group":
            from .group_consolidation import propose_groups as materialize
        elif mode == "wide":
            from .wide_plasticity import propose_wide as materialize
        elif mode == "individual":
            materialize = propose_core
        else:
            raise ValueError("Unknown core plasticity mode")
        patch = materialize(self.system, self.snapshot("core"), regions)
        verdict = self._compare("core", examine, None, patch)
        if commit and verdict.approved:
            patch.apply(self.system.model)
            self.reset()
            self._sealed = True
        return verdict, patch

    def _compare(self, kind, examine, candidate, patch=None):
        fingerprint = tuple(t.clone() for t in self.active.tensors())
        before = examine(None)
        with (nullcontext() if patch is None else patch.preview(self.system.model)):
            after = examine(candidate)
        if any(not torch.equal(v, t) for v,t in zip(self.active.tensors(), fingerprint)):
            raise RuntimeError("Exam altered the pending edit")
        if candidate is not None and any(not torch.equal(v,t) for v,t in
                zip(candidate.tensors(), self.snapshot(kind).tensors())):
            raise RuntimeError("Exam altered candidate memory")
        if before.keys() != after.keys():
            raise ValueError("Both branches require identical checks")
        results = []
        for key, (category, correct, _) in before.items():
            other, right, confidence = after[key]
            if (category != other or (category != "recall" and key in self._presented)):
                raise ValueError("Check identity changed or contains a practice problem")
            results.append(Outcome(key, category, correct, right, confidence))
        verdict = decide(kind, self.learned, results)
        weights = self.snapshot(kind).slow
        if not bool(weights.isfinite().all() and weights.count_nonzero()) or (
                patch is not None and not patch.size):
            return replace(verdict, approved=False, reasons=verdict.reasons+("empty or invalid edit",))
        return verdict
