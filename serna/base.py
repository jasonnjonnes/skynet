"""A complete, portable Serena generation. Only explicit saves create descendants."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import torch
from safetensors.torch import load_file, save_file

from .base_plasticity import FullCoreEditor
from .concept_trial import _load_practice, _save_practice
from .continual_sleep import generation, prepare
from .custom import ARCHIVED_HYBRID, HYBRID, METAPLASTIC, writer_kind
from .custom_io import (EXPANSION_VERSION, GROUP_WRITER_VERSION, PATHWAY_VERSION, TRANSFER_VERSION, UNCAPPED_VERSION,
                        expansion_width, group_writer_enabled, load_checkpoint, pathways_enabled,
                        save_verified_checkpoint, transfer_enabled, uncapped_enabled, writer_history)
from .sleep_checkpoint import load_sleep, save_sleep
from .speech_skills import SpeechSkills
from .verified_regional import checkpoint_tokenizer
from .wide_world_core import CircuitEncoder
from .world_development import development_checks
from .world_skills import WorldSkills
from .world_value import ReadingValue


FORMAT = "serena-base-1"
MANIFEST = "base.json"
POINTER = Path(__file__).resolve().parent.parent / ".serna/active-base.json"
SHARED = ("writer.", "verifier.edit.")
ORIGINAL_WRITER = "serena-subconscious-original"
WRITER_NAMES = {None: "legacy", ARCHIVED_HYBRID: "archived", HYBRID: "hybrid",
                METAPLASTIC: "metaplastic"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _local(path):
    text = str(path)
    if os.name == "nt" and re.match(r"^/mnt/[a-z]/", text):
        text = text[5].upper() + ":/" + text[7:]
    elif os.name != "nt" and re.match(r"^[a-zA-Z]:[\\/]", text):
        text = "/mnt/" + text[0].lower() + "/" + text[3:].replace("\\", "/")
    return Path(text).expanduser().resolve()


def default_path():
    if os.environ.get("SERENA_BASE"):
        return _local(os.environ["SERENA_BASE"])
    if not POINTER.exists():
        raise FileNotFoundError("Select a complete Serena generation with python -m serna.base activate PATH")
    reference = _read(POINTER)
    root = _local(reference["root"])
    if _read(root / MANIFEST)["identity"] != reference["identity"]:
        raise ValueError("Active Serena generation has been replaced")
    return root


def _digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity(files, config):
    return sha256(json.dumps([files, config], sort_keys=True, allow_nan=False).encode()).hexdigest()


def _save_tensors(data, path):
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in data.items()}, path)


def _freeze(net):
    net.eval().requires_grad_(False)
    net.encoder.system.model.eval().requires_grad_(False)


def _new_transfer(net, seed):
    """Reproduce the extension independently of previous random draws."""
    from .transfer import RelationalTransfer
    core = net.encoder.system.model
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        module = RelationalTransfer(net.bits, core.config.skills)
    return module.to(device=core.tokens.weight.device, dtype=torch.float32).eval().requires_grad_(False)


def _check_transfer_weights(module, saved):
    expected = module.state_dict()
    if (expected.keys() != saved.keys()
            or any(t.shape != expected[k].shape or t.dtype != expected[k].dtype or not t.isfinite().all()
                   for k, t in saved.items())
            or not 0 <= saved["count"].item() <= module.capacity):
        raise ValueError("Incomplete or invalid transfer weights")


def _import_practice(writer, directory, parent, seed):
    """Transfer only the new writer after checking its exact starting point."""
    plan = _read(directory / "plan.json")
    if (not isinstance(plan, dict) or plan.get("writer_architecture") != writer_kind(writer)
            or plan.get("parent") != parent or plan.get("controller_seed") != seed
            or any(type(plan.get(k)) is not int
                   for k in ("controller_seed", "seed", "steps", "worlds_per_step"))
            or min(plan["steps"], plan["worlds_per_step"]) < 1
            or not isinstance(plan.get("sha256"), dict)):
        raise ValueError("Writer practice requires this architecture, parent and initialization")
    expected = writer.state_dict()
    for kind in ("initial", "hybrid"):
        source = directory / (kind + ".safetensors")
        if _digest(source) != plan["sha256"].get(kind):
            raise ValueError("Writer practice checksum mismatch")
        saved = load_file(source)
        if saved.keys() != expected.keys() or any(
                p.shape != expected[k].shape or p.dtype != expected[k].dtype
                or not p.isfinite().all() for k, p in saved.items()):
            raise ValueError("Unexpected writer tensor")
        if kind == "initial" and any(not torch.equal(expected[k], p) for k, p in saved.items()):
            raise ValueError("Writer initialization does not match this generation")
    writer.load_state_dict(saved)
    return dict(seed=plan["seed"], steps=plan["steps"], worlds_per_step=plan["worlds_per_step"],
                sha256=plan["sha256"]["hybrid"], initial_sha256=plan["sha256"]["initial"])


def _rebase_writer_history(old, writer, inquiry, review):
    """Retain measured events and memories, migrating only compatible traces."""
    extend_strategy = writer_kind(writer) == METAPLASTIC

    def fresh(prior):
        if extend_strategy:
            # MetaWriter retains v2's strategy as a prefix. No earlier event
            # could have accumulated any of the additional state.
            if prior.strategy.size(-1) != old.context:
                raise ValueError("Unexpected prior writer strategy width")
            strategy = torch.nn.functional.pad(prior.strategy, (0, writer.context - old.context))
            return replace(prior, strategy=strategy)
        # Fast/slow describe the actual historical prediction in shared cue
        # coordinates. The old latent strategy and eligibility have no mapping.
        clean = writer.empty(*prior.fast.shape, device=prior.fast.device)
        return replace(clean, fast=prior.fast, slow=prior.slow)

    def records(visits):
        return [(fresh(prior), cue, effect, gain) for prior, cue, effect, gain in visits]

    batches = [replace(r, before=fresh(r.before)) for r in inquiry.replay]
    queue = [records(visits) for visits in review.records]
    pending = review.pending
    if pending is not None:
        pending = (records(pending[0]), pending[1])
    inquiry.replay.clear()
    inquiry.replay.extend(batches)
    review.records, review.pending = queue, pending


class SerenaBase:
    def __init__(self, net, table, tokenizer, metadata, root, identity, *, restore=False, space=None):
        self.net, self.table = net, table
        self.system = net.encoder.system
        self.core = self.system.model
        self.identity, self.root = identity, Path(root)
        self.metadata, self.tokenizer = metadata, tokenizer
        self.editor = FullCoreEditor(self.core)
        space = space or identity
        self.inquiry, self.opt = prepare(net, net.inquiry_value, deploy=True)
        self.review, self.cycle = load_sleep(self.root / "sleep.safetensors", self.inquiry,
                                            self.opt, space=space)
        _freeze(net)
        self.speech = SpeechSkills(self.system, space,
                                   source=self.root / "speech.safetensors" if restore else None,
                                   verifier=net.verifier)
        from .base_reader import BaseReader
        if restore:
            self.reader = BaseReader(self.core, tokenizer, load_file(self.root / "reader.safetensors"))
        else:
            self.reader = BaseReader.from_run(self.core, tokenizer,
                                              self.root.parent.parent / "serena-neural-scope")
        self._check()

    def teacher(self):
        from .base_teacher import TeacherSession
        return TeacherSession(self)

    def upgrade_writer(self, *, seed=731, practice=None):
        """Replace the shared writer while keeping unrelated sleep state intact."""
        from .hybrid_writer import HybridWriter
        self._check()
        if isinstance(self.net.writer, HybridWriter):
            raise ValueError(f"The current generation already uses {writer_kind(self.net.writer)}")
        return self._install_writer(HybridWriter, seed=seed, practice=practice)

    def upgrade_plasticity(self, *, seed=731, practice=None):
        """Extend a v2 hybrid with persistent plasticity and additional strategy state."""
        from .metaplastic import MetaWriter
        self._check()
        old = self.net.writer
        if writer_kind(old) != HYBRID:
            raise ValueError(f"Metaplasticity requires a {HYBRID} writer")
        return self._install_writer(lambda: MetaWriter.from_hybrid(old), seed=seed, practice=practice)

    def remove_plasticity_ceiling(self):
        """Change only the shared writer's plasticity rate rule in this working copy."""
        self._check()
        writer = self.net.writer
        if writer_kind(writer) != METAPLASTIC:
            raise ValueError(f"Uncapped plasticity requires a {METAPLASTIC} writer")
        if transfer_enabled(self.metadata) or uncapped_enabled(self.metadata):
            raise ValueError("Choose a capped parent without archived transfer")
        writer.uncapped = True
        self.metadata["uncapped_version"] = UNCAPPED_VERSION
        self._check()
        return writer

    def enable_pathways(self):
        """Enable transient inter-group communication with all weights and moments intact."""
        self._check()
        if writer_kind(self.net.writer) != METAPLASTIC:
            raise ValueError(f"Pathways require a {METAPLASTIC} writer")
        if pathways_enabled(self.metadata):
            raise ValueError("Pathways require a parent without pathways or transfer")
        self.metadata["pathway_version"] = PATHWAY_VERSION
        self.core.group_paths = True
        self._check()
        return self.core

    def enable_group_writer(self):
        """Give the shared writer direct group inputs without resetting learned moments."""
        self._check()
        writer = self.net.writer
        if writer_kind(writer) != METAPLASTIC:
            raise ValueError(f"Group connections require a {METAPLASTIC} writer")
        if transfer_enabled(self.metadata) or group_writer_enabled(self.metadata):
            raise ValueError("Choose a parent without transfer or group writer connections")
        self._check_writer_group()
        control = writer.enable_groups(self.core.config.skills)
        control.to(device=self.table.device, dtype=torch.float32).eval().requires_grad_(False)
        # The group controller is the last child of the shared writer. Match
        # prepare()'s parameter order on reopen, leaving prior Adam state intact.
        self.opt.param_groups[0]["params"].extend(control.parameters())
        self.core.group_paths = True
        self.metadata.update(pathway_version=PATHWAY_VERSION, group_writer_version=GROUP_WRITER_VERSION)
        self._check()
        return control

    def expand_writer(self, width=2048, *, seed=731):
        """Add shared plasticity controls without resetting learned weights or moments."""
        self._check()
        if writer_kind(self.net.writer) != METAPLASTIC:
            raise ValueError(f"Expansion requires a {METAPLASTIC} writer")
        if expansion_width(self.metadata) is not None or transfer_enabled(self.metadata):
            raise ValueError("Choose a writer without an expansion or archived transfer")
        settings = dict(expansion_version=EXPANSION_VERSION, expansion_width=width,
                        expansion_seed=seed)
        expansion_width({**self.metadata, **settings})
        self._check_writer_group()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            head = self.net.writer.expand(width).eval().requires_grad_(False)
        self.opt.param_groups[0]["params"].extend(head.parameters())
        self.metadata.update(settings)
        self._check()
        return head

    def _check_writer_group(self):
        groups = self.opt.param_groups
        owned = [id(p) for p in groups[0]["params"]]
        if (owned != [id(p) for p in self.net.writer.parameters()]
                or set(owned).intersection(id(p) for g in groups[1:] for p in g["params"])):
            raise ValueError("Sleep optimizer must own the shared writer exactly once and in order")

    def enable_transfer(self, *, seed=4781):
        """Reproduce the archived relational transfer experiment."""
        self._check()
        if writer_kind(self.net.writer) != METAPLASTIC:
            raise ValueError(f"Transfer requires a {METAPLASTIC} writer")
        if pathways_enabled(self.metadata):
            raise ValueError("Transfer requires a parent without pathways or transfer")
        settings = dict(transfer_version=TRANSFER_VERSION, transfer_seed=seed)
        transfer_enabled({**self.metadata, **settings})
        module = _new_transfer(self.net, seed)
        # prepare() enumerates these parameters last on reopening. Extending
        # the same group keeps Adam's existing per-parameter moments aligned.
        self.net.transfer = module
        self.opt.param_groups[-1]["params"].extend(module.parameters())
        self.core.group_paths = True
        self.metadata.update(settings)
        self._check()
        return module

    def _install_writer(self, factory, *, seed, practice):
        old = self.net.writer
        if type(seed) is not int:
            raise ValueError("Use an integer writer seed")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            writer = factory().cpu().eval().requires_grad_(False)
        kind = writer_kind(writer)
        provenance = {}
        if practice is not None:
            provenance["writer_practice"] = _import_practice(writer, Path(practice), self.identity, seed)
        writer.to(self.table.device)
        group = self.opt.param_groups[0]
        if {id(p) for p in group["params"]} != {id(p) for p in old.parameters()}:
            raise ValueError("The sleep optimizer does not own exactly the prior writer")
        _rebase_writer_history(old, writer, self.inquiry, self.review)
        for p in group["params"]:
            self.opt.state.pop(p, None)
        group["params"] = list(writer.parameters())
        self.core.native_writer = self.system.optimizer = self.net.writer = writer
        previous = dict(writer_architecture=self.metadata.get("writer_architecture", ORIGINAL_WRITER))
        for key in ("writer_seed", "writer_steps", "controller_seed", "writer_practice", "previous_writer"):
            if key in self.metadata:
                previous[key] = self.metadata.pop(key)
        self.metadata.update(writer_architecture=kind, previous_writer=previous,
                             controller_seed=seed, writer_seed=seed,
                             writer_steps=provenance.get("writer_practice", {}).get("steps", 0),
                             **provenance)
        self._check()
        return writer

    def _check(self):
        net = self.net
        kind = writer_kind(net.writer)
        if getattr(net.writer, "uncapped", False) is not uncapped_enabled(self.metadata):
            raise ValueError("Uncapped writer does not match the generation")
        head = getattr(net.writer, "expansion", None)
        if getattr(head, "width", None) != expansion_width(self.metadata):
            raise ValueError("Writer expansion does not match the generation")
        if head is not None:
            if any(p.dtype != torch.float32 or p.device != self.table.device for p in head.parameters()):
                raise ValueError("Incompatible writer expansion")
            self._check_writer_group()
        enabled = transfer_enabled(self.metadata)
        module = getattr(net, "transfer", None)
        if (enabled != (module is not None)
                or pathways_enabled(self.metadata) is not getattr(self.core, "group_paths", False)):
            raise ValueError("Disconnected transfer system or group pathways")
        control = getattr(net.writer, "group_control", None)
        if group_writer_enabled(self.metadata) != (control is not None):
            raise ValueError("Disconnected group writer")
        if control is not None:
            if (control.groups != self.core.config.skills
                    or any(p.dtype != torch.float32 or p.device != self.table.device
                           for p in control.parameters())):
                raise ValueError("Incompatible group writer")
            self._check_writer_group()
        if enabled:
            ids = [id(p) for p in module.parameters()]
            owned = [id(p) for group in self.opt.param_groups for p in group["params"]]
            if (not ids or len(ids) > len(self.opt.param_groups[-1]["params"])
                    or owned[-len(ids):] != ids or len(set(owned)) != len(owned)):
                raise ValueError("Transfer parameters missing or duplicated in the sleep optimizer")
        if not (self.core.native_writer is self.system.optimizer is net.writer
                and self.core.verifier is net.verifier.edit
                and self.speech.verifier is net.verifier
                and self.reader.core is self.core and self.reader.tokenizer is self.tokenizer
                and self.inquiry.active is net.inquiry_value
                and kind == self.metadata.get("writer_architecture")
                and getattr(net.writer, "mode", None) == ("hybrid" if kind is not None else None)
                and net.verifier.trained_steps.item() and net.verifier.token_steps.item()
                and net.skills is not None and net.foundation is not None
                and net.skills.memory and net.skills.skills and net.foundation.enabled
                and self.tokenizer.get_vocab_size() == self.system.vocabulary):
            raise ValueError("Incomplete or disconnected Serena learning state")

    def status(self):
        self._check()
        kind = self.metadata.get("writer_architecture")
        history = dict(writer_history=writer_history(self.net.writer)) if kind == METAPLASTIC else {}
        if kind == METAPLASTIC:
            history["uncapped"] = uncapped_enabled(self.metadata)
            if history["uncapped"]:
                history["uncapped_version"] = UNCAPPED_VERSION
        if transfer_enabled(self.metadata):
            history.update(transfer_enabled=True, transfer_archived=True,
                           transfer_version=TRANSFER_VERSION, transfer_seed=self.metadata["transfer_seed"],
                           transfer_profiles=int(self.net.transfer.count.item()),
                           transfer_parameters=sum(p.numel() for p in self.net.transfer.parameters()),
                           group_paths=self.core.group_paths)
        elif pathways_enabled(self.metadata):
            history.update(pathway_version=PATHWAY_VERSION, group_paths=True,
                           transfer_enabled=False, transfer_profiles=0, transfer_parameters=0)
        if group_writer_enabled(self.metadata):
            history.update(group_writer_version=GROUP_WRITER_VERSION,
                           group_writer_parameters=sum(p.numel() for p in self.net.writer.group_control.parameters()))
        width = expansion_width(self.metadata)
        if width is not None:
            history.update(expansion_version=EXPANSION_VERSION, expansion_width=width,
                           expansion_seed=self.metadata["expansion_seed"],
                           expansion_parameters=sum(p.numel() for p in self.net.writer.expansion.parameters()))
        return dict(identity=self.identity, core=self.editor.coverage(),
                    writer=WRITER_NAMES[kind], **history,
                    writer_architecture=self.metadata.get("writer_architecture", ORIGINAL_WRITER),
                    writer_parameters=sum(p.numel() for p in self.net.writer.parameters()),
                    vocabulary=self.system.vocabulary, regions=self.metadata["regions"],
                    shared_writer=True, shared_verifier=True,
                    verifier_steps=int(self.net.verifier.trained_steps),
                    token_steps=int(self.net.verifier.token_steps),
                    sleep_cycles=self.cycle, replay=len(self.inquiry.replay),
                    concept_replay=len(self.net.foundation.replay),
                    world_slots=len(self.net.skills.library), speech_slots=len(self.speech.library))

    def refresh(self):
        self.net.encoder.base = self.net.encoder.refresh()
        self.table = self.net.encoder.base.cues
        return self.table

    def apply(self, edit):
        edit.apply(self.core)
        self.refresh()

    def learn(self, inputs, observed, checks, outcomes):
        result = self.net.learn_experience(self.table, inputs, observed, checks, outcomes)
        self.metadata["pending_lessons"] = min(3, self.metadata.get("pending_lessons", 0) + 1)
        # This is a scheduling signal. A weak step is still part of the lesson.
        prior = self.metadata.get("stalled_lessons", 0)
        self.metadata["stalled_lessons"] = prior + 1 if result["live_gain"] <= 0 else 0
        result["sleep_due"] = self.metadata["stalled_lessons"] >= 3
        if result["sleep_due"]:
            result["sleep"] = self.sleep()
        return result

    def consolidate(self, state, checks, outcomes):
        """Teach from the readings actually taken during an investigation."""
        history = state.experience
        if history is None or history.x.size(1) < 8:
            raise ValueError("Need at least eight chosen readings to consolidate")
        return self.learn(history.x, history.y, checks, outcomes)

    def investigate(self, candidates, observe, *, budget, state=None):
        if state is None:
            state = self.net.empty(1)
        return self.net.investigate(state, candidates, observe, budget=budget, table=self.table)

    def learn_text(self, texts, **options):
        from .base_language import learn_text
        return learn_text(self, texts, **options)

    def pretrain_text(self, texts, **options):
        from .base_language import pretrain_text
        return pretrain_text(self, texts, **options)

    def speech_sleep(self, texts, **options):
        from .base_speech_sleep import speech_sleep
        return speech_sleep(self, texts, **options)

    def promote_speech(self, support, transfer, retention, *, batch=4):
        """Independent probes may assess promotion but may never teach the writer."""
        from .continual_language import _write
        _, slow, metrics = _write(self.system, support, self.net.verifier)
        decisions = self.speech.promote(slow, support, transfer, retention, batch=batch)
        return dict(verifier=metrics, promotion=decisions)

    @torch.enable_grad()
    def sleep(self, *, updates=1, seed=742921):
        """Advance the trained continual world curriculum with delayed credit."""
        from .base_training import rehearse_lessons
        if type(updates) is not int or updates < 1:
            raise ValueError("Use at least one sleep update")
        net = self.net
        self._check()
        net.train()
        for group in self.opt.param_groups:
            for p in group["params"]:
                p.requires_grad_(True)
        net.inquiry_value.eval()
        net.drive.eval()
        try:
            pending = self.metadata.get("pending_lessons", 0)
            feedback = rehearse_lessons(self, pending) if pending else None
            patch, visits, _, stats = generation(
                net, self.opt, self.inquiry, self.review, net.encoder.refresh(),
                seed=seed, cycle=self.cycle + 1, updates=updates, batch=12,
                replay_mode="selective", generation_seed=seed)
            self.apply(patch)
            checks = development_checks(net, self.table, 12, self.review.initial, key=19870412)
            evidence, outcome = self.review.update(checks, visits)
            self.cycle += 1
            self.metadata.update(pending_lessons=0, stalled_lessons=0)
            return dict(stats, cycle=self.cycle, edited=patch.size, review=asdict(outcome),
                        evidence=asdict(evidence), lesson_feedback=feedback)
        finally:
            _freeze(net)

    def save(self, folder):
        self._check()
        if transfer_enabled(self.metadata):
            _check_transfer_weights(self.net.transfer, self.net.transfer.state_dict())
        out = Path(folder).resolve()
        save_verified_checkpoint(self.core, out, dict(self.metadata, base_parent=self.identity))
        return self.finish_snapshot(out)

    def finish_snapshot(self, out):
        """Finish a fresh sharded save. The manifest commits all companion files last."""
        self._check()
        net, enc, bank = self.net, self.net.encoder, self.net.skills
        if (out / MANIFEST).exists() or (out / "learner.safetensors").exists():
            raise FileExistsError(out)
        tok = self.tokenizer.to_str().encode()
        (out / "tokenizer.json").write_bytes(tok)
        (out / "tokenizer.sha256").write_text(sha256(tok).hexdigest())
        _save_tensors({k: v for k, v in net.state_dict().items() if not k.startswith(SHARED)},
                      out / "learner.safetensors")
        calibration = dict(inputs=enc.inputs, readout=enc.readout, axes=net.foundation.axes)
        calibration.update({"bridge." + k: v for k, v in self.system.bridge.state_dict().items()})
        _save_tensors(calibration, out / "calibration.safetensors")
        _save_practice(out / "practice.safetensors", net.foundation)
        _save_tensors(self.reader.state_dict(), out / "reader.safetensors")
        config = dict(bits=enc.bits, batch=enc.batch, fidelity=enc.fidelity, layer=self.system.layer,
                      scale_by_margin=net.foundation.scale_by_margin,
                      bank={k: getattr(bank, k) for k in
                            ("minimum", "memory", "skills", "compose", "consensus")})
        files = {p.name: _digest(p) for p in out.iterdir() if p.is_file()}
        space = _identity(files, config)
        bank.rebind(space).save(out / "skills.safetensors")
        speech = SpeechSkills(self.system, space, verifier=net.verifier)
        self.speech.library.continued(speech.space).save(out / "speech.safetensors")
        save_sleep(out / "sleep.safetensors", self.review, self.inquiry, self.opt,
                   space=space, cycle=self.cycle)
        state = {f + ".safetensors": _digest(out / (f + ".safetensors"))
                 for f in ("skills", "speech", "sleep")}
        identity = _identity(state, space)
        _write(out / MANIFEST, dict(format=FORMAT, identity=identity, space=space, config=config,
                                    files=files, state=state))
        return identity


def verify_files(root):
    root = Path(root)
    manifest = _read(root / MANIFEST)
    if manifest["format"] != FORMAT:
        raise ValueError("Unsupported Serena base format")
    files, state = manifest["files"], manifest["state"]
    space = _identity(files, manifest["config"])
    if manifest["space"] != space or manifest["identity"] != _identity(state, space):
        raise ValueError("Mismatched Serena model and memory")
    index = "model.safetensors.index.json"
    expected = {index, "config.json", "tokenizer.json", "tokenizer.sha256",
                "learner.safetensors", "calibration.safetensors", "practice.safetensors",
                "reader.safetensors"} | set(_read(root / index)["weight_map"].values())
    if set(files) != expected or set(state) != {"skills.safetensors", "sleep.safetensors",
                                                "speech.safetensors"}:
        raise ValueError("Incomplete generation")
    for name, checksum in {**files, **state}.items():
        if Path(name).name != name or _digest(root / name) != checksum:
            raise ValueError(f"Damaged or mismatched Serena file {name}")
    return manifest


def load_base(path=None, *, device=None):
    root = default_path() if path is None else _local(path)
    manifest = verify_files(root)
    space, cfg = manifest["space"], manifest["config"]
    if device is None or str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    tokenizer = checkpoint_tokenizer(root)
    core, metadata = load_checkpoint(root, device)
    if metadata["active_tokens"] != tokenizer.get_vocab_size():
        raise ValueError("Wrong tokenizer")
    core.eval().requires_grad_(False)
    if device.type == "cpu":
        for k, p in core.named_parameters():
            if ".skills." not in k and p.dtype in (torch.float16, torch.bfloat16):
                p.data = p.data.float()
    core.enable_batched()
    if device.type == "cuda":
        # Release the unpacked banks before the first large sensory pass.
        torch.cuda.empty_cache()
    system = core.verified_learner(metadata["active_tokens"], layer=cfg["layer"])
    saved = {k: t.to(device) for k, t in load_file(root / "calibration.safetensors").items()}
    system.bridge.load_state_dict({k[7:]: v for k, v in saved.items() if k.startswith("bridge.")})
    enc = CircuitEncoder.from_calibration(system, saved["inputs"], saved["readout"],
                                          bits=cfg["bits"], batch=cfg["batch"], fidelity=cfg["fidelity"])
    net = core.world_learner(system.vocabulary, encoder=enc, bits=enc.bits)
    net.inquiry_value = ReadingValue().to(device)
    net.writer, net.verifier.edit = core.native_writer, core.verifier
    cached = load_file(root / "learner.safetensors")
    if transfer_enabled(metadata):
        net.transfer = _new_transfer(net, metadata["transfer_seed"])
        _check_transfer_weights(net.transfer, {k.removeprefix("transfer."): v for k, v in cached.items()
                                                if k.startswith("transfer.")})
    shared = {k: v for k, v in net.state_dict().items() if k.startswith(SHARED)}
    if cached.keys() & shared.keys():
        raise ValueError("Duplicate writer or edit verifier")
    net.load_state_dict({**cached, **shared})
    _freeze(net)
    net.skills = WorldSkills.load(root / "skills.safetensors", space, **cfg["bank"])
    coach = net.enable_core_learning()
    if coach.axes.shape != saved["axes"].shape:
        raise ValueError("Wrong predictor coordinates")
    coach.axes, coach.scale_by_margin = saved["axes"], cfg["scale_by_margin"]
    _load_practice(root / "practice.safetensors", coach)
    return SerenaBase(net, enc.base.cues, tokenizer, metadata, root, manifest["identity"],
                      restore=True, space=space)


def activate(base):
    """Point the local default at a generation that actually reopened."""
    base._check()
    identity = _read(base.root / MANIFEST)["identity"]
    if identity != base.identity:
        raise ValueError("Reopen the saved generation before activating it")
    _write(POINTER, dict(root=str(base.root), identity=identity))


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Run or continue the integrated regional Serena base")
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build", help="Import the local trained lineage into a new directory")
    build.add_argument("store", type=Path)
    build.add_argument("output", type=Path)
    upgrades = ("hybrid", "metaplastic")
    create = ("study", "sleep", *upgrades)
    for name in ("status", "activate", *create):
        command = sub.add_parser(name)
        if name == "activate":
            command.add_argument("path", type=Path)
        else:
            command.add_argument("--path", type=Path, help="defaults to the active base")
        if name in create:
            command.add_argument("--output", type=Path, required=True)
        if name in upgrades:
            command.add_argument("--seed", type=int, default=731)
            command.add_argument("--practice", type=Path,
                                 help="attach the matching writer practice export for this parent")
        if name == "study":
            command.add_argument("file", type=Path, help="UTF-8 study text, one observation per line")
            command.add_argument("--no-speech-sleep", action="store_true",
                                 help="skip training the writer and token verifier on later observations")
        if name == "sleep":
            command.add_argument("--updates", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.action == "build":
        from .base_build import import_lineage
        print(import_lineage(args.store, args.output))
        return
    if args.action in create and args.output.exists():
        parser.error("Select an unused output directory")
    base = load_base(args.path)
    result = dict(path=str(base.root), loaded=base.status())
    if args.action == "activate":
        activate(base)
        result["activated"] = str(POINTER)
    if args.action == "study":
        texts = [s for s in args.file.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not args.no_speech_sleep:
            result["speech_sleep"] = base.speech_sleep(texts)
        result["study"] = base.learn_text(texts)
    if args.action == "sleep":
        result["sleep"] = base.sleep(updates=args.updates)
    if args.action in upgrades:
        upgrade = base.upgrade_writer if args.action == "hybrid" else base.upgrade_plasticity
        upgrade(seed=args.seed, practice=args.practice)
        status = base.status()
        result.update({k: v for k, v in status.items() if k.startswith("writer")})
    if args.action in create:
        result.update(output=str(args.output), saved=base.save(args.output))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
