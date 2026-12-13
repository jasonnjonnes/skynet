"""Strict world-learner migration and portable neural verifier weights.

New learner checkpoints carry all verifier parameters and buffers. To reuse
one verifier independently, pass a final verifier-*.safetensors export to
`python -m serna.continual_trial --policies POLICIES --store NEW --verifier FILE`.
"""
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save
import torch

from .neural_verifier import NeuralVerifier


VERSION = "2"
PREFIX = "verifier."


def _validate(state, expected):
    """Check all source tensors before mutating even a single destination."""
    missing = expected.keys() - state.keys()
    extra = state.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch, missing {sorted(missing)}, extra {sorted(extra)}")
    for name, value in state.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError(f"Incompatible tensor dimensions or dtype for {name}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor {name}")
        if name.removeprefix(PREFIX) in ("trained_steps", "token_steps") and (value.ndim or value.item() < 0):
            raise ValueError("Invalid verifier training step count")


def _read(path, *, embedded=False):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        version = metadata.get("verifier_version", None if embedded else VERSION)
        if version not in (None, "1", VERSION):
            raise ValueError("Unsupported neural verifier checkpoint version")
        return {key:checkpoint.get_tensor(key) for key in checkpoint.keys()}, version, metadata


def _migrate_tokens(state, expected, prefix):
    """Only the entire absent token head and its counter form a valid v1 gap."""
    steps = prefix+"token_steps"
    block = {k for k in expected if k.startswith(prefix+"token.") or k == steps}
    if expected.keys() - state.keys() == block and steps in block:
        # A reused target can carry another checkpoint's calibrated weights.
        head = NeuralVerifier.new_token_head()
        state.update((prefix+"token."+k,v) for k,v in head.state_dict().items())
        state[steps] = torch.zeros_like(expected[steps], device="cpu")


def load_learner(net, path):
    """Migrate unversioned historical learners and embedded v1 verifiers."""
    state, version, _ = _read(path, embedded=True)
    expected = net.state_dict()
    # Only an entirely absent group of gates is a historical checkpoint.
    if not any(k.startswith("circuits.") for k in state):
        state.update((k,torch.zeros_like(v)) for k,v in expected.items() if k.startswith("circuits."))
    if version is None and not any(name.startswith(PREFIX) for name in state):
        legacy = {k:v for k,v in expected.items() if not k.startswith(PREFIX)}
        _validate(state, legacy)
        state.update((k,v) for k,v in expected.items() if k.startswith(PREFIX))
    else:
        if version in (None, "1"):
            _migrate_tokens(state, expected, PREFIX)
        _validate(state, expected)
    net.load_state_dict(state, strict=True)
    return net


def save_verifier(verifier, path):
    """Export a complete verifier, including the inherited edit head, without clobbering."""
    path = Path(path)
    state = {k:v.detach().cpu().contiguous() for k,v in verifier.state_dict().items()}
    _validate(state, verifier.state_dict())
    blob = save(state, metadata=dict(verifier_version=VERSION, width=str(verifier.width)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(blob)


def load_verifier(verifier, path, *, require_trained=False):
    """Accept v1, v2, or a complete raw verifier state_dict."""
    state, version, metadata = _read(path)
    if metadata.get("width", str(verifier.width)) != str(verifier.width):
        raise ValueError("Incompatible neural verifier width")
    expected = verifier.state_dict()
    if version == "1":
        _migrate_tokens(state, expected, "")
    _validate(state, expected)
    if require_trained and state["trained_steps"].item() < 1:
        raise ValueError("--verifier requires trained neural verifier weights")
    verifier.load_state_dict(state, strict=True)
    return verifier
