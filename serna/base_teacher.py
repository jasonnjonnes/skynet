"""Delayed external corrections on Serena's live regional learner.

The scored event is the next token, even if a teacher supplies a longer
continuation. Only supplied text is studied. Predictions never become labels.
"""
from dataclasses import dataclass, replace
from uuid import uuid4

import torch
from torch.nn import functional as F

from .arithmetic_teacher import Question, grade
from .continual_language import _replay, _signals, _speech_start, _token_evidence
from .custom import Event, REGIONS
from .hybrid_core import direct_writer
from .language import _precision
from .neural_verifier import Prediction
from .teacher_exam import answers, prompt as arithmetic_prompt


@dataclass(frozen=True)
class _Attempt:
    prompt: str
    prefix: tuple
    predicted: int
    forecast: Prediction
    regions: torch.Tensor
    eligibility: torch.Tensor | None


class TeacherSession:
    """A classroom with private, single-use predictions and shared core learning."""

    def __init__(self, base):
        self.base = base
        self.system = base.system
        self.verifier = base.net.verifier
        if self.system.optimizer is not base.net.writer or self.system.model is not base.core:
            raise ValueError("Teacher requires the shared regional writer")
        self.device = base.core.tokens.weight.device
        self.memory = _speech_start(self.system)
        self.monitor = self.verifier.initial(1)
        self.counts = torch.zeros(1, self.system.vocabulary, device=self.device)
        self._pending = {}

    def _encode(self, text):
        if not isinstance(text, str) or not text:
            raise ValueError("Provide nonempty lesson text")
        ids = tuple(self.base.tokenizer.encode(text, add_special_tokens=False).ids)
        if not ids or min(ids) < 0 or max(ids) >= self.system.vocabulary:
            raise ValueError("Invalid lesson tokens")
        return ids

    def _read(self, prefix):
        model = self.base.core
        tokens = torch.tensor([self.base.tokenizer.token_to_id("<bos>"), *prefix], device=self.device)
        recalled, _ = self.base.speech.recall(tokens)
        memory = replace(self.memory, fast=self.memory.fast + recalled.fast,
                         slow=self.memory.slow + recalled.slow)
        features = []
        hook = model.blocks[-1].register_forward_pre_hook(lambda _, args: features.append(args[0].detach()))
        try:
            with _precision(self.device):
                _, reading = self.system.read(
                    tokens[None], torch.full((1,), Event.SPEECH, device=self.device),
                    model.initial_state(1), memory, handoff="direct", update_memory=False)
        finally:
            hook.remove()
        return reading, features[0], memory

    @torch.no_grad()
    def predict(self, prompt):
        """Seal a full-vocabulary forecast without seeing any teacher answer."""
        prefix = self._encode(prompt)
        reading, inputs, memory = self._read(prefix)
        slow = _replay(self.system, inputs, replace(memory, fast=memory.slow), last_only=True)
        signals, token = _signals(reading.logits, slow[:, 0], self.counts)
        regions = reading.hidden.reshape(1, len(REGIONS), 4, -1).mean(-1).flatten(1)
        forecast = self.verifier.predict(self.monitor, signals, regions, speech=True)
        ticket = uuid4().hex
        eligibility = None
        if direct_writer(self.system.optimizer):
            # Local presynaptic activity and the response at forecast time.
            # No teacher answer, guessed token embedding or later trace.
            pre = F.normalize(reading.input_activity[0].float(), dim=-1)
            post = self.system.bridge.decode(reading.hidden[:, None].float())[0, 0]
            eligibility = F.normalize(post, dim=-1)[:, :, None] * pre[:, None, :]
        self._pending[ticket] = _Attempt(prompt, prefix, int(token), forecast, regions, eligibility)
        return dict(ticket=ticket, predicted_token=int(token), confidence=float(forecast.confidence))

    @torch.no_grad()
    def correct(self, ticket, expected, *, explanation=None, **study_options):
        """Apply signed feedback and study the supplied continuation and explanation.

        A later correction can arrive after other lessons. Grade the original
        forecast, then propose a write against the current weights.
        """
        if not isinstance(ticket, str) or ticket not in self._pending:
            raise ValueError("Unknown or already graded ticket")
        attempt = self._pending[ticket]
        if not isinstance(expected, str) or not expected:
            raise ValueError("Provide the teacher's expected continuation as text")
        lesson = attempt.prompt + expected
        ids = self._encode(lesson)
        cut = len(attempt.prefix)
        if ids[:cut] != attempt.prefix or len(ids) <= cut:
            raise ValueError("Use a token boundary between the prompt and continuation")
        texts = [lesson]
        if explanation is not None:
            self._encode(explanation)
            texts.append(explanation)
        token = torch.tensor(ids[cut], device=self.device)
        reading, inputs, active = self._read(attempt.prefix)
        proposal, decision = self.system.learn(self.memory, reading, token[None], consolidate=True)
        trial = replace(proposal, fast=active.fast + (proposal.fast - self.memory.fast),
                        slow=active.slow + (proposal.slow - self.memory.slow))
        facts = _token_evidence(self.system, inputs, active, trial, token)
        correct = torch.full_like(attempt.forecast.confidence, attempt.predicted == ids[cut])
        advice = self.verifier.assess(self.monitor, attempt.forecast, correct, attempt.regions, facts,
                                      writer_gain=decision.expected_gain.mean().reshape(1))
        if attempt.eligibility is not None:
            writer = self.system.optimizer
            error = advice.error.reshape(1, 1).expand(len(REGIONS), 1)
            revised = writer.feedback(proposal, error, trace=attempt.eligibility)
            # Consolidate the revised fast synapses from the original slow
            # state. The uncorrected proposal was used only for assessment.
            revised = writer.consolidate(replace(revised, slow=self.memory.slow), decision)
            study_options["_teacher_delta"] = (revised.slow - proposal.slow) * advice.rates
            proposal = revised
        memory = replace(proposal, fast=torch.lerp(self.memory.fast, proposal.fast, advice.rates),
                         slow=torch.lerp(self.memory.slow, proposal.slow, advice.rates))
        if hasattr(self.system.optimizer, "carry"):
            # The delayed correction already contributes a signed projection
            # above. Seed study with its sensitivity changes only, so the
            # classroom overlay and guessed response never become targets.
            carried = self.system.optimizer.carry(memory)
            study_options["_teacher_history"] = replace(self.system.empty(1),
                                                       strategy=carried.strategy,
                                                       protection=carried.protection)
        # The session advances only after the guided core commit succeeds.
        study = self.base.learn_text(texts, **study_options)
        self.memory = memory
        self.monitor = advice.hidden
        self.counts[0, ids[cut]] += 1
        del self._pending[ticket]
        return dict(predicted_token=attempt.predicted, expected_token=ids[cut],
                    token_correct=bool(correct), confidence=float(attempt.forecast.confidence),
                    signed_error=float(advice.error), write_rate=float(advice.rates), study=study)

    def teach_arithmetic(self, question: Question, **study_options):
        """Run the existing two-digit exercise alongside the open token forecast."""
        if not isinstance(question, Question) or max(question.a, question.b) > 9:
            raise ValueError("Use a single-digit addition or multiplication exercise")
        attempt = self.predict(arithmetic_prompt(question))
        scores = answers(self.system, self.base.tokenizer, [question], memory=self.memory)
        guess = int(scores.argmax(-1))
        # The checked addition chain and answer are created only after both attempts.
        correction = grade(question, guess)
        report = self.correct(attempt["ticket"], f"{correction.answer:02d}",
                              explanation=correction.explanation, **study_options)
        report["two_digit_exam"] = dict(guess=guess, correct=correction.correct, answer=correction.answer,
                                        explanation=correction.explanation)
        return report
