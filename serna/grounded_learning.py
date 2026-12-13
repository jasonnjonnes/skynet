"""Compare one-pass acquisition of text–event links and delayed writer training."""
from copy import deepcopy
import json

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .grounded_codes import Codes
from .lesson_study import checksum
from .metaplastic import MetaWriter
from .neural_verifier import NeuralVerifier
from .subconscious import forecast
from .verification import EditVerifier


def components(root, device):
    origin = json.loads((root / "origin.json").read_text())
    def read(name):
        path = root / f"{name}.safetensors"
        if checksum(path) != origin["files"][name]:
            raise ValueError("Changed source weights")
        return load_file(path, device=str(device))
    writer = MetaWriter()
    writer.expand(2048)
    writer.uncapped = True
    writer.load_state_dict(read("writer"))
    verifier = NeuralVerifier(EditVerifier(), width=origin["verifier_width"])
    verifier.load_state_dict(read("verifier"))
    codes = Codes(**read("codes"))
    return codes, writer.to(device).eval().requires_grad_(False), verifier.to(device).eval().requires_grad_(False)


def loss(logits, target):
    # Unobserved roles do not turn into negative labels. A shared feature
    # can be a mean of three signed signals and thus have a fractional target.
    terms = F.binary_cross_entropy_with_logits(logits, (target+1)*.5, reduction="none")
    return (terms * (target != 0)).sum() / (target != 0).sum().clamp_min(1)


class Learner:
    def __init__(self, codes, writer, verifier, mode, *, lr=.003):
        self.mode = mode
        self.writer = deepcopy(writer) if mode == "sleep" else writer
        self.verifier = verifier
        self.memory = writer.empty(1, 4*codes.entities.size(1), 4*codes.words.size(1))
        self.updates = 0
        self.sleeps = []
        self.pending = None
        if mode == "adam":
            self.head = torch.nn.Parameter(self.memory.fast.clone())
            self.opt = torch.optim.Adam([self.head], lr=lr)
        elif mode == "sleep":
            self.opt = torch.optim.AdamW(self.writer.parameters(), lr=.0002, weight_decay=0.)
        elif mode not in ("natural", "association"):
            raise ValueError(mode)

    @property
    def fast(self):
        return self.memory.fast[0]

    @property
    def persistent(self):
        # A gradient model or simple associative matrix has a single durable
        # copy. Serena has an independent slow matrix suitable for a reset.
        return self.memory.slow[0] if self.mode in ("natural", "sleep") else self.fast

    @torch.no_grad()
    def confidence(self, memory, cue):
        # Only the verifier's trained bit-level confidence head is used here.
        # It receives the forecasts before the event, with no true outcomes.
        fast, slow = [forecast(w, cue) for w in (memory.fast, memory.slow)]
        frequency = memory.evidence.mean(-1) / memory.count.squeeze(-1).clamp_min(1)
        signals = torch.stack((fast.tanh(), slow.tanh(), fast.abs().log1p(), slow.abs().log1p(),
                               (fast-slow).abs().log1p(), ((fast>0)==(slow>0)).float(), frequency,
                               (fast == 0).float(), fast.abs().sigmoid()), -1)
        return fast, self.verifier.answer.net(signals).squeeze(-1).sigmoid()

    def local(self, memory, x, y):
        """The exact same local rule operates online and inside a sleep replay."""
        prior, confidence = self.confidence(memory, x)
        error = (((prior > 0) == (y > 0)).float() - confidence) * (y != 0)
        proposal, decision = self.writer(memory, x, y)
        tag = .5 * (memory.trace + prior.tanh()[..., None] * x[:, None])
        proposal = self.writer.feedback(proposal, error, trace=tag)
        return self.writer.consolidate(proposal, decision)

    @torch.no_grad()
    def observe(self, x, y):
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("One witnessed event per step")
        x, y = x[None], y[None]
        if self.mode == "association":
            self.memory.fast.add_(y[..., None] * x[:, None])
        elif self.mode == "adam":
            with torch.enable_grad():
                self.opt.zero_grad(set_to_none=True)
                error = loss(forecast(self.head, x), y)
                error.backward()
                self.opt.step()
            self.memory.fast.copy_(self.head)
        else:
            if self.mode == "sleep" and self.updates % 100 == 76:
                self.pending = self.memory
            self.memory = self.local(self.memory, x, y)
        self.updates += 1

    @torch.no_grad()
    def sleep(self, x, y):
        """Eight writes receive credit for sixteen later *study* observations.

        Recompute this suffix from its original starting state with the
        practiced policy. No second count and no optimizer during awake use.
        """
        if (self.mode != "sleep" or self.pending is None or self.updates % 100
                or x.size(0) != 24 or y.size(0) != 24):
            raise ValueError("Incomplete sleep window")
        before = self.pending
        with torch.enable_grad():
            self.writer.requires_grad_(True)
            try:
                self.opt.zero_grad(set_to_none=True)
                memory = before
                for a,b in zip(x[:8], y[:8], strict=True):
                    memory = self.local(memory, a[None], b[None])
                later = x[None, 8:]
                target = y[None, 8:]
                error = (loss(forecast(memory.fast,later),target)
                         + loss(forecast(memory.slow,later),target)) * .5
                error.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.writer.parameters(), 1., error_if_nonfinite=True)
                self.opt.step()
            finally:
                self.opt.zero_grad(set_to_none=True)
                self.writer.requires_grad_(False)
        memory = before
        for a,b in zip(x,y,strict=True):
            memory = self.local(memory, a[None], b[None])
        if not memory.fast.isfinite().all() or not (memory.count == self.updates).all():
            raise RuntimeError("Replay changed the lesson count or produced invalid weights")
        self.sleeps.append(dict(at=self.updates, loss=float(error), grad=float(norm),
                                drift=float((memory.fast - self.memory.fast).norm())))
        self.memory = memory
        self.pending = None
