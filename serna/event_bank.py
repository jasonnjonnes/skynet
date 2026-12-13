"""Training-only bank of same-domain distractors for regional event prediction."""
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F

from .contrastive import FrozenTarget


class EventBank(nn.Module):
    """Fixed targets prevent the encoder and predictor agreeing on a constant."""
    def __init__(self, target, ids, temperature=0.12):
        super().__init__()
        if ids.ndim != 2 or len(ids) % 2 or not len(ids) or temperature <= 0:
            raise ValueError("Need equally sized, nonempty dialogue and story banks")
        self.target = target
        self.temperature = temperature
        self.length = ids.size(1)
        with torch.no_grad():
            for name, rows in zip(("dialogue", "stories"), ids.chunk(2)):
                vectors = torch.cat([target(x) for x in rows.split(128)])
                self.register_buffer(name, vectors.detach())

    @classmethod
    def from_cache(cls, path, overlay, device):
        """Load only training rows and frozen projections. Check the source overlay."""
        path = Path(path)
        info = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256((Path(overlay) / "report.json").read_bytes()).hexdigest() != info["source_digest"]:
            raise ValueError("Use the overlay used to construct this event bank")
        if "tokenizer_digest" in info and hashlib.sha256(
                (Path(overlay)/"tokenizer.json").read_bytes()).hexdigest() != info["tokenizer_digest"]:
            raise ValueError("Event tokenizer differs from the cached tokenizer")
        with safe_open(path, framework="pt", device="cpu") as f:
            train = f.get_tensor("train.ids")
            if train.shape != (2 * info["count"], 192) or (
                    hashlib.sha256(train.numpy().tobytes()).hexdigest() != info["hashes"]["train"]):
                raise ValueError("Invalid event bank rows")
            ids = train[:, 64:128].to(device)
            table = f.get_tensor("embedding").to(device)
            projection = f.get_tensor("observation_latent.weight").to(device)
        return cls(FrozenTarget.fit(table, projection, ids), ids)

    def loss(self, expected, tokens, mask, domain):
        """Score completed events only. Labels never enter the causal state."""
        if domain not in ("dialogue", "stories"):
            raise ValueError(f"Unknown domain {domain}")
        if tokens.size(1) > self.length:
            raise ValueError("Event length exceeds bank length")
        if tokens.size(1) < self.length:
            return expected.sum() * 0., tokens.new_zeros(())
        with torch.autocast(expected.device.type, enabled=False):
            bank = getattr(self, domain)
            active = mask.all(1)
            with torch.no_grad():
                positive = self.target(tokens, mask)
                # Do not use the gold event or a near-identical vector as a negative.
                exclude = (positive @ bank.T) >= .9999
            pred = F.normalize(expected.float(), dim=-1)
            correct = (pred * positive).sum(1, keepdim=True)
            negatives = (pred @ bank.T).masked_fill(exclude, -torch.inf)
            scores = torch.cat((correct, negatives), 1) / self.temperature
            cost = -F.log_softmax(scores, dim=1)[:, 0]
        return (cost * active).sum(), active.sum()
