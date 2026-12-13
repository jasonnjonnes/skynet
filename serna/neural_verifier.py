"""A recurrent advisor. Answer forecasts precede the observation, edit forecasts follow it.

No threshold, accept/reject flag or memory restoration is part of this API.
Only the verifier loss can train the verifier, and it cannot train the writer.
"""
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .circuit_confidence import ConfidenceHead


@dataclass(frozen=True)
class Prediction:
    answer_logits: torch.Tensor       # [batch, readings, outputs]
    prospect_logits: torch.Tensor     # [batch, readings, 3]
    summary: torch.Tensor
    token_features: torch.Tensor | None = None

    @property
    def confidence(self):
        return self.answer_logits.sigmoid()

    @property
    def prospects(self):
        return self.prospect_logits.sigmoid()


@dataclass(frozen=True)
class Assessment:
    prediction: Prediction
    correct: torch.Tensor
    hidden: torch.Tensor
    edit_logits: torch.Tensor         # [batch, 3]
    rates: torch.Tensor               # [batch, readings, outputs], detached

    @property
    def outlook(self):
        return self.edit_logits.sigmoid()

    @property
    def error(self):
        return self.correct - self.prediction.confidence.detach()

    def sleep_loss(self, prospects, outcomes, *, checked=None):
        # All targets are observed after the corresponding forecasts. No
        # implicit negative labels for unanswered questions or missing grades.
        answer = self.correct if checked is None else checked.detach()
        return (F.binary_cross_entropy_with_logits(self.prediction.answer_logits, answer)
                + F.binary_cross_entropy_with_logits(self.prediction.prospect_logits, prospects.detach())
                + F.binary_cross_entropy_with_logits(self.edit_logits, outcomes.detach()))


@dataclass(frozen=True)
class Trace:
    hidden: torch.Tensor
    regions: torch.Tensor
    last: Assessment | None = None

    def fork(self, rows):
        # Last report is a training receipt, never an input to a new forecast.
        return Trace(self.hidden.index_select(0, rows), self.regions.index_select(0, rows))


class NeuralVerifier(nn.Module):
    """One recurrent state per task, shared parameters across worlds and outputs."""
    def __init__(self, edit, width=1280):
        super().__init__()
        self.width = width
        # Preserve the existing neural edit judge's learned features and four
        # continuous forecasts. Its historical .review() gate is never called.
        self.edit = deepcopy(edit).float().requires_grad_(True)
        self.answer = ConfidenceHead()
        self.signals = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 32))
        self.context = nn.Linear(width+24, 32)
        self.correction = nn.Linear(32, 1)
        self.prospects = nn.Linear(32, 3)
        # Post-observation evidence comprises answer state, six regional
        # summaries, signed feedback, the writer's estimate and edit evidence.
        self.encode = nn.Sequential(nn.Linear(32+24+4+4+64, width), nn.SiLU())
        self.recurrent = nn.GRUCell(width, width)
        self.outcome = nn.Sequential(nn.Linear(width+4, 64), nn.SiLU(), nn.Linear(64, 3))
        self.register_buffer("trained_steps", torch.zeros((), dtype=torch.long))
        # On a many-way token prediction even the most likely option can have
        # less than 50% probability. A binary bit head cannot assume that here.
        self.token = self.new_token_head()
        self.register_buffer("token_steps", torch.zeros((), dtype=torch.long))

    @staticmethod
    def new_token_head():
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(47011)
            token = nn.Sequential(nn.Linear(41,32), nn.SiLU(), nn.Linear(32,1))
            nn.init.zeros_(token[-1].weight)
            nn.init.zeros_(token[-1].bias)
        return token

    def initial(self, batch):
        return self.context.weight.new_zeros(batch, self.width)

    def token_logits(self, features):
        prior = torch.logit(features[...,8], eps=1e-6)
        return prior + self.token(features).squeeze(-1)

    def predict(self, h, signals, regions, *, speech=False):
        """Before feedback. Candidate scores cannot see their outcomes or one another."""
        if (signals.ndim != 4 or signals.size(-1) != 9 or regions.shape != (len(signals),24)
                or h.shape != (len(signals),self.width)):
            raise ValueError("Expected nine answer features, six regional summaries and one state per stream")
        x = signals.detach().float()
        context = self.context(torch.cat((h, regions.detach().float()), -1))
        z = F.silu(self.signals(x) + context[:,None,None])
        token_features = None
        if speech:
            token_features = torch.cat((x,z), -1)
            confidence = self.token_logits(token_features)
        else:
            confidence = (self.answer.net(x) + self.correction(z)).squeeze(-1)
        pooled = z.mean(2)
        return Prediction(confidence, self.prospects(pooled), pooled.mean(1), token_features)

    def assess(self, h, forecast, correct, regions, evidence, *, writer_gain=None):
        """After feedback and a provisional write, before seeing its later effects."""
        if (correct.shape != forecast.answer_logits.shape or evidence.shape != (len(h),64)
                or regions.shape != (len(h),24)):
            raise ValueError("Mismatched forecast and feedback")
        correct = correct.detach().float()
        if writer_gain is None:
            writer_gain = h.new_zeros(len(h))
        residual = correct - forecast.confidence.detach()
        feedback = torch.stack((correct.mean((1,2)), residual.mean((1,2)),
                                residual.abs().mean((1,2)), writer_gain.detach().reshape(len(h))), -1)
        features = evidence.detach().float()
        old = self.edit(features).sigmoid()
        x = torch.cat((forecast.summary, regions.detach().float(), feedback, old,
                       features.asinh()), -1)
        hidden = self.recurrent(self.encode(x), h)
        logits = self.outcome(torch.cat((hidden,old), -1))
        # A poor forecast can soften a write, never suppress it. In particular
        # an incorrect answer is evidence to learn from, not a veto on learning.
        gain, risk, durable = logits.detach().sigmoid().unbind(1)
        advice = ((gain + 1-risk + durable)/3)[:,None,None]
        rates = .72 + .20*advice + .04*(1-residual)
        return Assessment(forecast, correct, hidden, logits, rates)
