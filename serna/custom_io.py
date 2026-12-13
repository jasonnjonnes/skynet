"""Initialize, load, and exercise the custom Serena checkpoint format."""

from dataclasses import asdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file
import torch

from .custom import (ARCHIVED_HYBRID, HYBRID, METAPLASTIC, REGIONS, CustomSerena, Event,
                     LegacySerena, SerenaConfig, writer_kind)


FORMAT = "serena-regional"
LEGACY_FORMAT = "serena-recurrent-v1"
VERIFIER_VERSION = 1
TRANSFER_VERSION = "serena-transfer-1"
PATHWAY_VERSION = "serena-pathways-1"
GROUP_WRITER_VERSION = "serena-group-writer-1"
UNCAPPED_VERSION = "serena-uncapped-1"
EXPANSION_VERSION = "serena-writer-expansion-1"
_NATIVE_PREFIXES = ("native_writer.", "verifier.")


def config_for(size):
    return SerenaConfig() if size == "full" else SerenaConfig.tiny()


def parameter_summary(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    c = model.config
    result = {"parameters": total, "writable_weights_per_session": c.skills * c.memory_width ** 2}
    if isinstance(model, CustomSerena):
        result.update(regions=list(REGIONS), groups_per_region=c.skills, rounds=2,
                      max_revisions=model.reasoner.limit,
                      plastic_links_per_session=len(REGIONS) * (len(REGIONS) - 1))
    else:
        experts = sum(p.numel() for block in model.blocks for p in block.skills.parameters())
        result["parameters_with_one_skill"] = total - experts + experts // c.skills
    return result


def inspect(size):
    config = config_for(size)
    with torch.device("meta"):
        model = CustomSerena(config)
    return {"format": FORMAT, "size": size, "config": asdict(config), **parameter_summary(model)}


def initialize(path, *, size, seed):
    path = path.resolve()
    if path.exists():
        raise ValueError(f"A checkpoint already exists at {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = CustomSerena(config_for(size))
    finally:
        torch.set_default_dtype(original_dtype)

    metadata = {"format": FORMAT, "size": size, "seed": seed, "dtype": "bfloat16",
                "training_steps": 0, "config": asdict(model.config), **parameter_summary(model)}
    return _save_sharded(model, path, metadata)


def _save_sharded(model, path, metadata):
    with TemporaryDirectory(dir=path.parent, prefix=".serena-init-") as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir()
        weight_map = {}
        shard = {}
        shard_bytes = 0
        shard_index = 0

        def flush():
            nonlocal shard_index, shard_bytes
            shard_index += 1
            filename = f"model-{shard_index:03}.safetensors"
            save_file(shard, staging / filename)
            weight_map.update(dict.fromkeys(shard, filename))
            shard.clear()
            shard_bytes = 0

        for name, value in model.state_dict().items():
            size_bytes = value.numel() * value.element_size()
            if shard and shard_bytes + size_bytes > 512 * 2**20:
                flush()
            shard[name] = value.detach().cpu().contiguous()
            shard_bytes += size_bytes
        if shard:
            flush()
        (staging / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (staging / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}, indent=2) + "\n", encoding="utf-8",
        )
        staging.rename(path)
    return {**metadata, "directory": str(path), "weight_shards": shard_index}


def transfer_enabled(metadata):
    """Identify the archived relational transfer extension."""
    if "transfer_version" not in metadata and "transfer_seed" not in metadata:
        return False
    seed = metadata.get("transfer_seed")
    if ("pathway_version" in metadata or "group_writer_version" in metadata or "uncapped_version" in metadata
            or "expansion_version" in metadata
            or metadata.get("transfer_version") != TRANSFER_VERSION
            or metadata.get("writer_architecture") != METAPLASTIC
            or type(seed) is not int or not -(1 << 63) <= seed < 1 << 64):
        raise ValueError("Incomplete or unsupported transfer checkpoint")
    return True


def pathways_enabled(metadata):
    """Both formats use transient group links. Only the archive owns a transfer bank."""
    if transfer_enabled(metadata):
        return True
    if "pathway_version" not in metadata:
        return False
    if (metadata["pathway_version"] != PATHWAY_VERSION
            or metadata.get("writer_architecture") != METAPLASTIC):
        raise ValueError("Incomplete or unsupported pathway checkpoint")
    return True


def group_writer_enabled(metadata):
    """A group controller is an extension of the shared metaplastic writer."""
    if "group_writer_version" not in metadata:
        return False
    if (metadata["group_writer_version"] != GROUP_WRITER_VERSION
            or metadata.get("pathway_version") != PATHWAY_VERSION
            or metadata.get("writer_architecture") != METAPLASTIC
            or "transfer_version" in metadata or "transfer_seed" in metadata):
        raise ValueError("Incomplete or unsupported group writer checkpoint")
    return True


def uncapped_enabled(metadata):
    """Only explicitly versioned descendants use the unclipped plasticity rate."""
    if "uncapped" in metadata:
        raise ValueError("Use uncapped_version to specify the writer's plasticity rule")
    if "uncapped_version" not in metadata:
        return False
    if (metadata["uncapped_version"] != UNCAPPED_VERSION
            or metadata.get("writer_architecture") != METAPLASTIC
            or "transfer_version" in metadata or "transfer_seed" in metadata):
        raise ValueError("Incomplete or unsupported uncapped writer checkpoint")
    return True


def expansion_width(metadata):
    """Reconstruct the residual head only for explicitly expanded descendants."""
    if not {"expansion_version","expansion_width","expansion_seed"}.intersection(metadata):
        return None
    width, seed = metadata.get("expansion_width"), metadata.get("expansion_seed")
    if (metadata.get("expansion_version") != EXPANSION_VERSION
            or metadata.get("writer_architecture") != METAPLASTIC
            or "transfer_version" in metadata or "transfer_seed" in metadata
            or type(width) is not int or width < 1
            or type(seed) is not int or not -(1 << 63) <= seed < 1 << 64):
        raise ValueError("Incomplete or unsupported writer expansion")
    return width


def _check_version(metadata):
    pathways_enabled(metadata)
    group_writer_enabled(metadata)
    uncapped_enabled(metadata)
    expansion_width(metadata)
    if "writer_architecture" in metadata and (
            metadata["writer_architecture"] not in (ARCHIVED_HYBRID, HYBRID, METAPLASTIC)
            or "verifier_version" not in metadata):
        raise ValueError("Unsupported native writer checkpoint")
    if "verifier_version" not in metadata:
        return False
    version = metadata["verifier_version"]
    if type(version) is not int or version != VERIFIER_VERSION:
        raise ValueError(f"Unsupported verifier version {version!r}.")
    return True


def _check_native_weights(weights):
    for name, value in weights.items():
        if not name.startswith(_NATIVE_PREFIXES):
            continue
        if name == "verifier.ready":
            if value.dtype != torch.bool or value.is_meta or value.ndim or not value.item():
                raise ValueError("The native verifier must be trained and ready.")
            continue
        if value.dtype != torch.float32 or value.is_meta or not torch.isfinite(value).all():
            raise ValueError(f"Expected finite FP32 weights for {name}.")
        if name == "verifier.scale" and not (value > 0).all():
            raise ValueError("Expected positive verifier normalization scales.")
        if name == "verifier.threshold" and (value.ndim or not 0 <= value.item() <= 1):
            raise ValueError("Expected a verifier threshold in [0, 1].")


def writer_history(writer):
    """Describe the current persistent history without duplicating its data in JSON."""
    persistent = writer.state_dict()
    return {name: dict(shape=list(value.shape), nonzero=int(value.count_nonzero()))
            for name, value in writer.named_buffers() if name in persistent}


def _attach_native(model, metadata):
    model.attach_verifier(writer_architecture=metadata.get("writer_architecture"))
    model.group_paths = pathways_enabled(metadata)
    if group_writer_enabled(metadata):
        model.native_writer.enable_groups(model.config.skills)
    if metadata.get("writer_architecture") == METAPLASTIC:
        model.native_writer.uncapped = uncapped_enabled(metadata)
        width = expansion_width(metadata)
        if width is not None:
            model.native_writer.expand(width)
    return model


def save_verified_checkpoint(model, path, metadata):
    """Package a regional model, its writer and its verifier in a new directory."""
    path = Path(path).resolve()
    if path.exists():
        raise ValueError(f"A checkpoint already exists at {path}.")
    if not isinstance(model, CustomSerena) or metadata.get("format", FORMAT) != FORMAT:
        raise ValueError("Only a regional Serena checkpoint supports a verifier.")
    _check_version({"verifier_version": VERIFIER_VERSION, **metadata})
    if getattr(model, "group_paths", False) is not pathways_enabled(metadata):
        raise ValueError("Group pathways do not match the checkpoint")
    config = asdict(model.config)
    if metadata.get("config", config) != config:
        raise ValueError("Checkpoint configuration does not match this model.")
    kind = writer_kind(getattr(model, "native_writer", None))
    if metadata.get("writer_architecture", kind) != kind:
        raise ValueError("Writer does not match the checkpoint architecture")
    if group_writer_enabled(metadata) != (getattr(model.native_writer, "group_control", None) is not None):
        raise ValueError("Group writer does not match the checkpoint")
    if getattr(model.native_writer, "uncapped", False) is not uncapped_enabled(metadata):
        raise ValueError("Uncapped writer does not match the checkpoint")
    head = getattr(model.native_writer, "expansion", None)
    if getattr(head, "width", None) != expansion_width(metadata):
        raise ValueError("Writer expansion does not match the checkpoint")
    if kind is not None:
        if model.native_writer.mode != "hybrid":
            raise ValueError("A comparison arm cannot replace the active hybrid policy")
        metadata = dict(metadata, writer_architecture=kind)
    with torch.device("meta"):
        expected = _attach_native(CustomSerena(model.config), metadata).state_dict()
    weights = model.state_dict()
    if weights.keys() != expected.keys() or any(weights[k].shape != v.shape for k, v in expected.items()):
        raise ValueError("Expected a complete regional model with a native writer and verifier.")
    _check_native_weights(weights)
    if kind == METAPLASTIC:
        metadata = dict(metadata, writer_history=writer_history(model.native_writer))
    saved = {"training_steps": 0, **metadata, "format": FORMAT, "config": config,
             "dtype": str(model.tokens.weight.dtype).removeprefix("torch."),
             "verifier_version": VERIFIER_VERSION, **parameter_summary(model)}
    for key in ("directory", "weight_shards"):
        saved.pop(key, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    return _save_sharded(model, path, saved)


def load_checkpoint(path, device):
    metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
    architecture = {FORMAT: CustomSerena, LEGACY_FORMAT: LegacySerena}.get(metadata.get("format"))
    if architecture is None:
        raise ValueError(f"Expected a {FORMAT} checkpoint.")
    config = SerenaConfig(**metadata["config"])
    weight_map = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    upgrade = architecture is CustomSerena and "max_revisions" not in metadata
    verified = _check_version(metadata)
    if verified and (architecture is not CustomSerena or upgrade):
        raise ValueError("A verified checkpoint requires the regional reasoning loop.")
    with torch.device("meta"):
        model = CustomSerena(config, with_reasoner=False) if upgrade else architecture(config)
        if verified:
            _attach_native(model, metadata)
    if set(weight_map) != set(model.state_dict()):
        raise ValueError("Checkpoint index keys do not match the configured model.")
    tensors = {}
    for name in sorted(set(weight_map.values())):
        if not re.fullmatch(r"model-[0-9]{3,}\.safetensors", name):
            raise ValueError(f"Invalid custom Serena shard {name!r}.")
        shard = load_file(path / name, device="cpu")
        if set(shard) != {key for key, file in weight_map.items() if file == name}:
            raise ValueError(f"Unexpected tensor keys in {name}.")
        if verified:
            _check_native_weights(shard)
        tensors.update({key: value.to(device=device) for key, value in shard.items()})
    model.load_state_dict(tensors, strict=True, assign=True)
    if verified:
        # assign=True replaces the parameter objects built on the meta device.
        model.native_writer.eval().requires_grad_(False)
        model.verifier.eval().requires_grad_(False)
    if upgrade:
        model.attach_reasoner()
    return model, metadata


def smoke(path, *, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, metadata = load_checkpoint(path, device)
    model.eval()
    event = torch.tensor([Event.MESSAGE], device=device)
    outcome = torch.tensor([Event.OUTCOME], device=device)
    events = torch.tensor([[1, 6, 8]], device=device)
    observation = torch.tensor([[11, 12]], device=device)
    seen = []
    handles = [expert.register_forward_hook(lambda module, inputs, output, i=i, k=k: seen.append((i, k)))
               for i, block in enumerate(model.blocks) for k, expert in enumerate(block.skills)]
    with torch.inference_mode():
        initial = model.initial_state(1)
        try:
            first = model.observe(events, event, initial)
        finally:
            for handle in handles:
                handle.remove()
        snapshot = first.state.snapshot()
        second = model.observe(observation, outcome, first.state)
        restored = model.observe(observation, outcome, model.restore(snapshot))
        frozen = model.observe(events, event, initial, update_memory=False)
        speech = model.speech_logits(second.hidden[:, -1:])

    skill = first.skill.item()
    checks = {
        "recurrent_state_restores": torch.equal(second.hidden, restored.hidden),
        "writable_weights_restore": torch.equal(second.state.fast_weights, restored.state.fast_weights),
        "experience_changes_weights": bool(first.state.fast_weights.count_nonzero().item()),
        "fixed_weight_control": not bool(frozen.state.fast_weights.count_nonzero().item()),
        "finite_action_predictions": torch.isfinite(second.next_latents).all().item(),
        "finite_monitor": torch.isfinite(second.monitor_logits).all().item(),
        "finite_speech_logits": torch.isfinite(speech).all().item(),
    }
    if first.activity is None:
        checks["one_skill_per_layer"] = seen == [(index, skill) for index in range(model.config.layers)]
    else:
        active = first.activity > 0
        checks["partial_activation"] = 0 < active.sum().item() < active.numel()
        checks["active_groups_executed"] = len(seen) == active.any((0, 1)).sum().item()
        checks["feedback_reaches_second_round"] = not torch.equal(first.activity[:, :, :, 0], first.activity[:, :, :, 1])
    result = {"format": metadata["format"], "device": device, "training_steps": metadata["training_steps"],
              **parameter_summary(model), "snapshot_bytes": len(snapshot), "checks": checks,
              "passed": all(checks.values())}
    if device == "cuda":
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return result


def fit_tokenizer(paths, output, *, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    special = ["<pad>", "<bos>", "<eos>", "<unk>"]
    if vocab_size < 260:
        raise ValueError("Byte-level BPE needs space for 256 bytes and four special tokens.")
    if output.exists():
        raise ValueError(f"A tokenizer already exists at {output}.")
    tokenizer = Tokenizer(models.BPE(unk_token=special[-1]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train([str(path) for path in paths], trainer)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(tokenizer.to_str(pretty=True) + "\n")
    return {"tokenizer": str(output), "vocabulary": tokenizer.get_vocab_size(), "target_vocabulary": vocab_size}
