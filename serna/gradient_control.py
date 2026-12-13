"""Standard online backpropagation control for the world writer.

Use one control per independent stream of batches. Lane order stays fixed
because each lane carries its own optimizer moments across observations.
"""
from dataclasses import replace
import math

import torch
from torch.nn import functional as F

from .subconscious import Synapses, forecast


class GradientControl:
    """Train private copies of the same fast and slow local prediction matrices."""

    def __init__(self, lr, optimizer="adam", steps=1):
        if optimizer not in ("adam", "sgd"):
            raise ValueError("Expected 'adam' or 'sgd'")
        if not math.isfinite(lr) or lr <= 0 or type(steps) is not int or steps < 1:
            raise ValueError("Use a positive learning rate and integer steps per reading")
        self.lr, self.steps = lr, steps
        self._method = torch.optim.Adam if optimizer == "adam" else torch.optim.SGD
        self.optimizer = None
        self.readings = self.updates = 0

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, memory: Synapses, cues, targets):
        """Use signed changes as labels. Additional passes repeat only this reading."""
        if (cues.ndim != 3 or targets.ndim != 3 or not cues.size(1)
                or cues.shape[:2] != targets.shape[:2]
                or memory.fast.shape != (len(cues), targets.size(2), cues.size(2))
                or memory.slow.shape != memory.fast.shape
                or not ((targets == 1) | (targets == -1)).all()):
            raise ValueError("Expected aligned input features and signed effects")
        if self.optimizer is None:
            self._weights = tuple(torch.nn.Parameter(w.clone()) for w in (memory.fast, memory.slow))
            self.optimizer = self._method(self._weights, lr=self.lr)
        else:
            # Prior proposals may have been modified by the common verifier
            # and skill fitter. Start each event at the accepted weights.
            for w, active in zip(self._weights, (memory.fast, memory.slow), strict=True):
                if w.shape != active.shape or w.dtype != active.dtype or w.device != active.device:
                    raise ValueError("Use a fresh gradient control for a new stream")
                w.copy_(active)

        # No graph through the writer, encoder, feedback labels or earlier
        # observations. Clone so this works inside inference_mode as well.
        a = cues.detach().to(memory.fast, copy=True)
        b = targets.detach().to(memory.fast, copy=True)
        evidence = memory.evidence.detach()
        with torch.enable_grad():
            for cue, target in zip(a.unbind(1), b.unbind(1), strict=True):
                # Keep evidence in the same order as the natural writer.
                evidence = evidence + cue[:, None, :] * target[:, :, None]
                for _ in range(self.steps):
                    self.optimizer.zero_grad(set_to_none=True)
                    # Mean binary cross entropy over outputs. Sum independent
                    # lanes and heads so adding a lane cannot change SGD's rate.
                    loss = sum(F.softplus(-target * forecast(w, cue)).mean(-1).sum()
                               for w in self._weights)
                    loss.backward()
                    self.optimizer.step()
                    self.updates += 1
                self.readings += 1
        self.optimizer.zero_grad(set_to_none=True)
        fast, slow = (w.detach().clone() for w in self._weights)
        candidate = replace(memory, fast=fast, slow=slow, evidence=evidence,
                            count=memory.count + a.size(1))
        return candidate, fast.new_zeros(len(fast))
