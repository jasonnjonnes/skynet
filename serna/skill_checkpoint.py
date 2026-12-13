"""Reconstruct an advisory world learner without writing to its archives."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from .custom import REGIONS
from .custom_io import load_checkpoint
from .verified_regional import checkpoint_tokenizer
from .verifier_checkpoint import load_learner
from .wide_ledger import PatchLedger
from .wide_plasticity import WidePatch
from .wide_world_core import CircuitEncoder
from .world_value_exam import load_policy
from .world_value_train import restore


def world_space(net, table):
    """Bind skills to the effective post-edit weights and cue coordinates.

    Hash each tensor separately to avoid copying a second whole core to RAM.
    Packed GLU banks share the parameter storage represented in state_dict.
    """
    enc = net.encoder
    system = enc.system
    core = system.model
    if table.shape != (1 << net.bits, net.nfeatures) or not torch.isfinite(table).all():
        raise ValueError("Invalid world cue table")
    digest = sha256()

    def header(value):
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n")

    header(dict(format="serna-world-space-1", regions=REGIONS, config=asdict(core.config),
                bits=net.bits, features=net.nfeatures, layer=system.layer,
                vocabulary=system.vocabulary))
    learner = net.state_dict()
    # Pre-gate libraries used this exact namespace. Trained gates change it.
    if not any(v.count_nonzero() for k,v in learner.items() if k.startswith("circuits.")):
        learner = {k:v for k,v in learner.items() if not k.startswith("circuits.")}
    for name, state in (("core", core.state_dict()), ("learner", learner),
                        ("bridge", system.bridge.state_dict()),
                        ("encoding", dict(inputs=enc.inputs, readout=enc.readout, table=table))):
        for key, value in sorted(state.items()):
            header([name, key, list(value.shape), str(value.dtype)])
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
            for chunk in raw.split(8 << 20):
                digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


def _encoder(source, origin, device):
    checkpoint = Path(origin["checkpoint"])
    tok = checkpoint_tokenizer(checkpoint)
    core, metadata = load_checkpoint(checkpoint, device)
    if metadata["active_tokens"] != tok.get_vocab_size():
        raise ValueError("Wrong vocabulary")
    core.eval().requires_grad_(False)
    if device.type == "cpu":
        # CPU inference does not use CUDA autocast. Packed GLUs dispatch in
        # their own dtype and must retain the archived BF16 patch coordinates.
        for name, parameter in core.named_parameters():
            if ".skills." not in name and parameter.dtype in (torch.float16, torch.bfloat16):
                parameter.data = parameter.data.float()
    core.enable_batched()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    encoder = CircuitEncoder(core.verified_learner(tok.get_vocab_size()))
    baseline = load_file(source/"baseline.safetensors")["cues"]
    # A CPU reconstruction of a CUDA run solves a different floating point
    # system and gets a separate fingerprint from its actual cues.
    cross_device = (device.type == "cpu" and
                    json.loads((source/"complete.json").read_text()).get("peak_gib", 0) > 0)
    if (encoder.base.cues.shape != baseline.shape or not torch.isfinite(baseline).all()
            or (not cross_device and not torch.equal(encoder.base.cues.cpu(), baseline))):
        raise RuntimeError("Core encoding differs from the original world trial")
    return encoder


@contextmanager
def open_learner(archive: Path, *, device=None, library=None, continuation=None, attach_library=True):
    """Load an advisory endpoint, optionally with a further saved sleep.

    A continuation contains a coherent edit chain, learner and library. Reject
    mixing its weights with a file from another point in training.
    """
    if continuation is not None and library is not None:
        raise ValueError("A sleep continuation already includes its library")
    archive = Path(archive)
    details = json.loads((archive/"plan.json").read_text())
    seed = details["seed"]
    continual = Path(details["source"])
    plan = json.loads((continual/"plan.json").read_text())
    source = Path(plan["source"])
    origin = json.loads((source/"plan.json").read_text())
    if (not json.loads((archive/"complete.json").read_text()).get("restored")
            or not (continual/"locked.json").is_file() or not (source/"complete.json").is_file()
            or seed not in plan["seeds"] or seed not in origin["seeds"]
            or min(plan["cycles"], origin["cycles"]) < 1):
        raise ValueError("Expected a completed advisory learner and both source runs")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    # Do not allow a legacy file to inherit previous verifier defaults.
    learner = archive/f"learner-{seed}.safetensors"
    with safe_open(learner, framework="pt", device="cpu") as saved:
        if not {"verifier.trained_steps", "verifier.token_steps"}.issubset(saved.keys()):
            raise ValueError("Advisory learner needs both trained verifier heads")
    encoder = _encoder(source, origin, device)
    core = encoder.system.model
    prior, extra = PatchLedger(), PatchLedger()
    try:
        net, _ = restore(encoder, source, origin, seed, prior)
        net.inquiry_value = load_policy(Path(plan["policies"]), seed, "ranked", device)
        for cycle in range(1, plan["cycles"]+1):
            patch = WidePatch.load(continual/f"edit-{seed}-loop-{cycle}.safetensors")
            patch.apply(core)
            extra.add(patch)
        extra.verify(core)
        # The final learner embeds the updated policy and both calibrated heads.
        load_learner(net, learner)
        if net.verifier.trained_steps.item() < 1 or net.verifier.token_steps.item() < 1:
            raise ValueError("Advisory learner needs both trained verifier heads")
        net.eval().requires_grad_(False)
        table = encoder.refresh().cues
        space = world_space(net, table)
        if continuation is not None:
            directory = Path(continuation)
            run = json.loads((directory/"results.json").read_text())
            if (not json.loads((directory/"complete.json").read_text()).get("restored")
                    or run["from_space"] != space):
                raise ValueError("Incomplete sleep or mismatched parent checkpoint")
            count = run.get("cycles")
            if count is not None and (type(count) is not int or count<1):
                raise ValueError("Invalid number of sleep edits")
            files = (["edit.safetensors"] if count is None else
                     [f"edit-{i}.safetensors" for i in range(1,count+1)])
            for filename in files:
                patch = WidePatch.load(directory/filename)
                patch.apply(core)
                extra.add(patch)
            extra.verify(core)
            load_learner(net,directory/"learner.safetensors")
            table = encoder.refresh().cues
            space = world_space(net,table)
            if space != run["space"]:
                raise ValueError("Inconsistent sleep checkpoint")
            library = directory/"skills.safetensors"
        if attach_library:
            net.bind_library(table,path=library,space=space)
        yield net, table, space
    finally:
        extra.restore(core)
        prior.restore(core)
        if not torch.equal(encoder.refresh().cues, encoder.base.cues):
            raise RuntimeError("Original world encoding was not restored")
