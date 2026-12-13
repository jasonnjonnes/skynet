"""Versioned CPU snapshots of context-addressed memory and skill weights."""

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from safetensors import safe_open
from safetensors.torch import save
import torch


_FORMAT = "serna-skill-library-1"
_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True)
class Recall:
    name: str
    version: int
    weights: torch.Tensor


@dataclass(frozen=True)
class _Revision:
    parent: int
    key: torch.Tensor
    weights: torch.Tensor


def _kind(kind):
    if not isinstance(kind, str) or kind not in ("memory", "skill"):
        raise ValueError("Expected memory or skill")


def _slot(kind, name):
    _kind(kind)
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", name):
        raise ValueError("Expected an opaque slot identifier")
    return kind, name


def _copy(tensor, rank):
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or tensor.dtype not in _FLOATS or tensor.ndim != rank or not tensor.numel()):
        raise ValueError(f"Expected a nonempty floating tensor of rank {rank}")
    value = tensor.detach().to(device="cpu", copy=True).contiguous()
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite library data")
    return value


def _unit(key):
    key = _copy(key, 1).double()
    scale = key.abs().max()
    if scale == 0:
        raise ValueError("A zero cue has no direction")
    key = key / scale
    return key / key.norm()


class SkillLibrary:
    """Use a separate space for each checkpoint fingerprint and adapter layout."""

    def __init__(self, space: str):
        if not isinstance(space, str) or not space.strip():
            raise ValueError("A checkpoint and adapter namespace is required")
        self._space = hashlib.sha256(space.encode()).hexdigest()
        self._layout = None
        self._history = {}
        self._active = {}
        self.revision = 0

    def matches(self, space):
        return isinstance(space, str) and self._space == hashlib.sha256(space.encode()).hexdigest()

    def entries(self, kind):
        """Snapshot active versions, never exposing mutable library tensors."""
        _kind(kind)
        return tuple(self.lookup(*slot) for slot in self._active if slot[0] == kind)

    def clone(self):
        """Branch for independent evaluation or prospective updates."""
        return deepcopy(self)

    def continued(self, space):
        """Preserve prior revisions across a trusted training checkpoint."""
        bank = self.clone()
        bank._space = SkillLibrary(space)._space
        return bank

    def __len__(self):
        return len(self._active)

    def store(self, kind, name, key, weights) -> int:
        slot = _slot(kind, name)
        cue, value = _unit(key), _copy(weights, 3)
        layout = (len(cue), *value.shape, str(value.dtype))
        if self._layout is not None and self._layout != layout:
            raise ValueError("Incompatible cue dimension, weight shape or dtype")
        self._layout = layout
        history = self._history.setdefault(slot, [])
        history.append(_Revision(self._active.get(slot, 0), cue, value))
        self._active[slot] = len(history)
        self.revision += 1
        return len(history)

    def lookup(self, kind, name):
        slot = _slot(kind, name)
        version = self._active.get(slot)
        if version is None:
            return None
        return Recall(name, version, self._history[slot][version-1].weights.clone())

    def recall(self, kind, key, *, threshold=.8, margin=.05):
        _kind(kind)
        if not -1 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("Invalid cosine threshold or margin")
        cue = _unit(key)
        if self._layout is not None and len(cue) != self._layout[0]:
            raise ValueError("Incompatible cue dimension")
        slots = [s for s in self._active if s[0] == kind]
        if not slots:
            return None
        keys = torch.stack([self._history[s][self._active[s]-1].key for s in slots])
        scores, indices = (keys @ cue).clamp(-1, 1).topk(min(2, len(slots)))
        # Double-precision normalization can leave an identical cue just below 1.
        if scores[0] + 1e-12 < threshold:
            return None
        if len(slots) > 1 and scores[0] - scores[1] < max(margin, 1e-12):
            return None
        return self.lookup(*slots[int(indices[0])])

    def rollback(self, kind, name):
        """Restore the active revision's parent, or leave an initial revision intact."""
        slot = _slot(kind, name)
        if slot not in self._active:
            return None
        parent = self._history[slot][self._active[slot]-1].parent
        if not parent:
            return None
        self._active[slot] = parent
        self.revision += 1
        return self.lookup(*slot)

    def save(self, path):
        """Create a new file containing just the slot index, cue vectors and weights."""
        slots, rows = [], []
        for slot, history in self._history.items():
            slots.append([*slot, self._active[slot], [r.parent for r in history]])
            rows.extend(history)
        tensors = {}
        if rows:
            tensors = {"keys": torch.stack([r.key for r in rows]),
                       "weights": torch.stack([r.weights for r in rows])}
        metadata = dict(format=_FORMAT, space=self._space, layout=json.dumps(self._layout),
                        slots=json.dumps(slots))
        data = save(tensors, metadata=metadata)
        with Path(path).open("xb") as file:
            file.write(data)

    @classmethod
    def load(cls, path, space):
        library = cls(space)
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = file.metadata() or {}
            if (set(meta) != {"format", "space", "layout", "slots"}
                    or meta["format"] != _FORMAT or meta["space"] != library._space):
                raise ValueError("Incompatible skill library or checkpoint namespace")
            slots = json.loads(meta["slots"])
            if not isinstance(slots, list) or set(file.keys()) != ({"keys", "weights"} if slots else set()):
                raise ValueError("Invalid library contents")
            if slots:
                keys, weights = file.get_tensor("keys"), file.get_tensor("weights")
                if (keys.ndim != 2 or keys.dtype != torch.float64 or weights.ndim != 4
                        or len(weights) != len(keys)):
                    raise ValueError("Incompatible library tensors")
            offset = 0
            for entry in slots:
                if not isinstance(entry, list) or len(entry) != 4:
                    raise ValueError("Invalid slot record")
                kind, name, active, parents = entry
                slot = _slot(kind, name)
                if (slot in library._history or not isinstance(parents, list)
                        or type(active) is not int or not 1 <= active <= len(parents)
                        or offset + len(parents) > len(keys)):
                    raise ValueError("Invalid or duplicate slot")
                for i, parent in enumerate(parents):
                    if type(parent) is not int or not (0 <= parent <= i) or (i and parent == 0):
                        raise ValueError("Invalid revision history")
                    library._active[slot] = parent
                    library.store(kind, name, keys[offset], weights[offset])
                    offset += 1
                library._active[slot] = active
            if (slots and offset != len(keys)) or meta["layout"] != json.dumps(library._layout):
                raise ValueError("Mismatched library layout")
        return library
