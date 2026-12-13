"""Train a subconscious to choose reversible edits to the conscious core."""

from copy import deepcopy
import json
import math
from pathlib import Path
import random
from shutil import copyfile
import time

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F

from .custom import Event
from .plasticity import copy_groups
from .custom_io import load_checkpoint
from .language import (_apply_language_weights, _batch_indices, _device, _logits,
                       _overlay_report, _precision, _progress, _trainable)
from .reading import question_batch
from .skill_tasks import demonstrations
from .skill_training import _data, _encode, evaluate


FAMILIES = ("math", "python", "workflow")
BANK_FOR_STREAM = {"math": 0, "gsm8k": 0, "python": 1, "mbpp": 1, "workflow": 2}
PHASES = ("core", "bank", "controller", "controller", "controller")
CORE_STREAMS = ("prose", "gsm8k", "workflow", "mbpp", "math", "python")
EDIT_STREAMS = ("math", "python", "workflow", "gsm8k", "mbpp", "workflow")
MIN_GAIN = 0.02


class CoreEditor(nn.Module):
    """Predict the benefits of edits to three disjoint core projections."""

    def __init__(self, model, rank=32):
        super().__init__()
        self.layers = tuple(range(model.config.layers - len(FAMILIES), model.config.layers))
        if self.layers[0] < 0:
            raise ValueError("The editor requires at least three core blocks.")
        width = model.config.width
        # Give the edit controller its own trainable copy of the subconscious read and consolidation.
        self.evidence = deepcopy(model.core_to_subconscious).float()
        self.cell = deepcopy(model.consolidate).float()
        self.utility = nn.Linear(model.config.subconscious_width, len(FAMILIES))
        nn.init.zeros_(self.utility.weight)
        nn.init.constant_(self.utility.bias, -0.1)
        self.banks = nn.ModuleList(
            nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False))
            for _ in self.layers
        )
        for bank in self.banks:
            nn.init.zeros_(bank[1].weight)

    def edits(self, choices):
        return {layer: (bank, (choices == index).float())
                for index, (layer, bank) in enumerate(zip(self.layers, self.banks))}

    def confidence(self, hidden, address):
        extra = hidden.new_zeros((*hidden.shape[:-1], self.evidence.in_features - hidden.shape[-1]))
        return self.utility(self.cell(self.evidence(torch.cat((hidden, extra), dim=-1)), address)).float()

    @torch.inference_mode()
    def plan(self, model, prefixes, pad):
        device = model.tokens.weight.device
        width = max(map(len, prefixes))
        ids = torch.tensor([prefix + [pad] * (width - len(prefix)) for prefix in prefixes], device=device)
        ends = torch.tensor([len(prefix) - 1 for prefix in prefixes], device=device)
        events = torch.full((len(prefixes),), Event.SPEECH, device=device)
        with _precision(device):
            step = model.observe(ids, events, model.initial_state(len(prefixes)), update_memory=False)
            forecast = self.confidence(step.hidden[range(len(prefixes)), ends], step.editor_context)
        values, choices = forecast.max(dim=-1)
        return torch.where(values > MIN_GAIN, choices, -1)


def load_editor(model, language):
    path = language / "editor.safetensors"
    if not path.is_file():
        return None
    editor = CoreEditor(model).to(model.tokens.weight.device)
    editor.load_state_dict(load_file(path, device="cpu"))
    return editor.eval()


def _answer_scores(logits, targets, pad):
    losses = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=pad, reduction="none")
    mask = targets != pad
    correct = ((logits.argmax(dim=-1) == targets) | ~mask).all(dim=1)
    return losses.sum(dim=1) / mask.sum(dim=1), correct


@torch.no_grad()
def compare_candidates(model, editor, inputs, targets, pad, vocabulary):
    """Run the unchanged core and each candidate on identical task tokens."""
    device = inputs.device
    batch = inputs.shape[0]
    branches = len(FAMILIES) + 1
    choices = torch.arange(-1, len(FAMILIES), device=device).repeat_interleave(batch)
    expanded = inputs.repeat(branches, 1)
    events = torch.full((expanded.shape[0],), Event.SPEECH, device=device)
    with _precision(device):
        step = model.observe(expanded, events, model.initial_state(expanded.shape[0]), update_memory=False,
                             core_edits=editor.edits(choices))
        logits = model.speech_logits(step.hidden, vocabulary).float()
        loss, correct = _answer_scores(logits, targets.repeat(branches, 1), pad)
        loss = loss.view(branches, batch).transpose(0, 1)
        correct = correct.view(branches, batch).transpose(0, 1)
        # The last prompt token is causal. Its hidden state cannot see later answer tokens.
        prefix_end = (targets != pad).long().argmax(dim=1)
        features = step.hidden[range(batch), prefix_end]
    return loss, correct, features, step.editor_context[:batch]


def _gain(loss, correct):
    exact = correct.float()
    return loss[:, :1] - loss[:, 1:] + 0.75 * (exact[:, 1:] - exact[:, :1])


class Trainer:
    def __init__(self, model, editor, streams, tokenizer, *, batch_size, seed):
        self.model, self.editor, self.streams = model, editor, streams
        self.device = model.tokens.weight.device
        self.pad, self.vocab = tokenizer.token_to_id("<pad>"), tokenizer.get_vocab_size()
        tail = tuple(f"blocks.{i}." for i in range(model.config.layers - 4, model.config.layers))
        self.saved = {name: value for name, value in model.named_parameters() if _trainable(name)}
        self.core = {name: value for name, value in self.saved.items()
                     if name.startswith(tail) or name.startswith("final_norm.")}
        model.requires_grad_(False)
        self.groups = {
            "core": list(self.core.values()),
            "bank": list(editor.banks.parameters()),
            "controller": [value for name, value in editor.named_parameters() if not name.startswith("banks.")],
        }
        rates = {"core": 0.00015, "bank": 0.001, "controller": 0.0004}
        self.optimizers = {name: torch.optim.AdamW(values, lr=rates[name], foreach=True)
                           for name, values in self.groups.items()}
        rng = random.Random(seed)
        self.batches = {(phase, task): _batch_indices(len(records), batch_size, random.Random(rng.randrange(2**32)))
                        for phase in self.groups for task, records in streams.items()}
        self.phase = None
        self.counts = dict.fromkeys(self.groups, 0)
        self.outcomes = dict.fromkeys(FAMILIES, 0)

    def _set_phase(self, phase):
        if self.phase == phase:
            return
        for name, values in self.groups.items():
            for value in values:
                value.requires_grad_(name == phase)
        self.phase = phase

    def _batch(self, phase, task):
        indices = next(self.batches[phase, task])
        if task == "prose":
            batch = self.streams[task][indices].to(self.device)
            return batch[:, :-1], batch[:, 1:]
        return question_batch([self.streams[task][index] for index in indices], self.pad, self.device)

    def advance(self, phase, task):
        self._set_phase(phase)
        inputs, targets = self._batch(phase, task)
        optimizer = self.optimizers[phase]
        optimizer.zero_grad(set_to_none=True)
        with _precision(self.device):
            if phase == "controller":
                loss, exact, hidden, address = compare_candidates(
                    self.model, self.editor, inputs, targets, self.pad, self.vocab,
                )
                gains = _gain(loss, exact).clamp(-4, 4)
                predicted = self.editor.confidence(hidden, address)
                rollback = gains.new_zeros((gains.shape[0], 1))
                desired = torch.cat((rollback, gains - MIN_GAIN), dim=1)
                utilities = torch.cat((rollback, predicted - MIN_GAIN), dim=1)
                cost = F.smooth_l1_loss(predicted, gains) + 0.25 * F.kl_div(
                    (utilities * 3).log_softmax(dim=-1), (desired * 3).softmax(dim=-1), reduction="batchmean",
                )
                self.outcomes[FAMILIES[BANK_FOR_STREAM[task]]] += inputs.shape[0]
            else:
                edits = None
                if phase == "bank":
                    bank = BANK_FOR_STREAM[task]
                    edits = {self.editor.layers[bank]: (self.editor.banks[bank], inputs.new_ones(inputs.shape[0]))}
                logits = _logits(self.model, inputs, self.vocab, core_edits=edits)
                cost = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=self.pad)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(self.groups[phase], 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.counts[phase] += 1
        return float(cost.detach().item())


@torch.inference_mode()
def _held_out_comparison(model, editor, tokenizer, tests):
    families = {
        "math": tests["math"],
        "python": [task.example for task in tests["python"]],
        "workflow": [example for task in tests["workflow"] for example in demonstrations(task)],
    }
    pad = tokenizer.token_to_id("<pad>")
    device = model.tokens.weight.device
    results = {}
    for name, examples in families.items():
        records = _encode(examples, tokenizer, 256)
        if not records:
            raise ValueError(f"No held-out {name} edit probes fit the sequence limit.")
        losses, exacts, choices = [], [], []
        for offset in range(0, len(records), 4):
            batch = records[offset:offset + 4]
            inputs, targets = question_batch(batch, pad, device)
            loss, exact, features, address = compare_candidates(model, editor, inputs, targets, pad,
                                                                tokenizer.get_vocab_size())
            with _precision(device):
                values, indices = editor.confidence(features, address).max(dim=-1)
            choice = torch.where(values > MIN_GAIN, indices + 1, 0)
            losses.append(loss)
            exacts.append(exact)
            choices.append(choice)
        loss, exact, choice = (torch.cat(values) for values in (losses, exacts, choices))
        selected = loss.gather(1, choice[:, None]).squeeze(1)
        selected_exact = exact.gather(1, choice[:, None]).squeeze(1)
        gains = _gain(loss, exact)
        results[name] = {
            "examples": len(records),
            "selected": dict(zip(("rollback", *FAMILIES), torch.bincount(choice, minlength=4).tolist())),
            "without_edit_loss": loss[:, 0].mean().item(), "selected_edit_loss": selected.mean().item(),
            "without_edit_exact": int(exact[:, 0].sum().item()), "selected_edit_exact": int(selected_exact.sum().item()),
            "candidate_mean_gain": dict(zip(FAMILIES, gains.mean(dim=0).tolist())),
        }
    return results


def _write_json(path, body):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_weights(path, parameters):
    temporary = path.with_suffix(".tmp")
    save_file({name: value.detach().cpu().contiguous() for name, value in parameters.items()}, temporary)
    temporary.replace(path)


def _summary(result):
    return {name: {key: value for key, value in data.items() if key not in ("trials", "traces", "routes")}
            for name, data in result.items()}


def train_editor(checkpoint, language, data, output, *, minutes, batch_size, device, seed):
    if output.exists():
        raise ValueError(f"An edit-controller run already exists at {output}.")
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError("The training budget must be positive and finite.")
    parent = _overlay_report(checkpoint, language)
    device = _device(device)
    torch.manual_seed(seed)
    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    streams, validation, tests = _data(data, tokenizer, seed)
    _progress(f"Loading Serena for {minutes:g} minutes of core, bank, and controller training.")
    model, metadata = load_checkpoint(checkpoint, device)
    if device.type == "cpu":
        model.float()
    _apply_language_weights(model, language)
    editor = load_editor(model, language) or CoreEditor(model).to(device)
    trainer = Trainer(model, editor, streams, tokenizer, batch_size=batch_size, seed=seed)
    output.mkdir(parents=True)
    report = {
        "base_id": parent["base_id"], "length": parent["length"], "seed": seed, "parameters": metadata["parameters"],
        "starting_overlay": str(language.resolve()), "data": str(data.resolve()), "target_minutes": minutes,
        "bank_layers_zero_indexed": dict(zip(FAMILIES, editor.layers)),
        "trainable_parameters_by_role": {name: sum(value.numel() for value in params)
                                         for name, params in trainer.groups.items()},
        "training_examples": {name: len(records) for name, records in streams.items()},
        "policy_label": "counterfactual answer loss and exact greedy-token match",
    }
    _progress("Scoring the starting checkpoint before the timed training loop.")
    report["before"] = evaluate(model, tokenizer, validation, tests, batch_size)
    _write_json(output / "report.json", report)
    elapsed, step = 0.0, 0
    checkpoint_at = 300.0
    group_losses = {phase: [] for phase in trainer.counts}
    stream_index = dict.fromkeys(trainer.counts, 0)
    started = time.monotonic()
    while elapsed + time.monotonic() - started < minutes * 60 or step < len(PHASES):
        phase = PHASES[step % len(PHASES)]
        source = CORE_STREAMS if phase == "core" else EDIT_STREAMS
        name = source[stream_index[phase] % len(source)]
        stream_index[phase] += 1
        group_losses[phase].append(trainer.advance(phase, name))
        step += 1
        current_time = elapsed + time.monotonic() - started
        if step == len(PHASES) or step % 100 == 0:
            values = ", ".join(f"{name} {sum(items) / len(items):.3f}" for name, items in group_losses.items() if items)
            _progress(f"Update {step} | {current_time:.1f}/{minutes * 60:.0f}s | {values}")
            for items in group_losses.values():
                items.clear()
        if current_time >= checkpoint_at:
            elapsed = current_time
            point = output / "checkpoints" / f"update-{step:05}"
            point.mkdir(parents=True)
            _save_weights(point / "changed-core.safetensors", trainer.core)
            _save_weights(point / "editor.safetensors", editor.state_dict())
            _write_json(point / "progress.json", {"updates": trainer.counts, "feedback_examples": trainer.outcomes,
                                                 "training_seconds": elapsed})
            checkpoint_at += 300.0
            _progress(f"Saved {point.name} at {elapsed / 60:.1f} minutes.")
            started = time.monotonic()
    report["training_seconds"] = elapsed + time.monotonic() - started
    report["updates"] = trainer.counts
    report["controller_feedback_examples"] = trainer.outcomes
    _save_weights(output / "language.safetensors", trainer.saved)
    _save_weights(output / "editor.safetensors", editor.state_dict())
    copy_groups(language, output)
    copyfile(language / "tokenizer.json", output / "tokenizer.json")
    if (language / "writer.safetensors").is_file():
        copyfile(language / "writer.safetensors", output / "writer.safetensors")
        report["writer_overlay"] = True
    _write_json(output / "report.json", report)
    _progress("Comparing held-out answers from the trained core with and without the learned edits.")
    report["after_core_only"] = evaluate(model, tokenizer, validation, tests, batch_size)
    report["after_controller"] = evaluate(model, tokenizer, validation, tests, batch_size, editor=editor)
    report["held_out_edits"] = _held_out_comparison(model, editor, tokenizer, tests)
    _write_json(output / "report.json", report)
    return {"directory": str(output.resolve()), "training_seconds": report["training_seconds"],
            "updates": report["updates"], "before": _summary(report["before"]),
            "after_core_only": _summary(report["after_core_only"]),
            "after_controller": _summary(report["after_controller"]), "held_out_edits": report["held_out_edits"]}
