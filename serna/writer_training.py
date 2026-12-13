"""Train the subconscious from measured effects of its proposed memory writes."""

from collections import defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
import random
from shutil import copyfile
from tempfile import TemporaryDirectory
import time

from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from .custom import CustomSerena, Event, is_writer_parameter
from .plasticity import copy_groups
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _device, _overlay_report, _precision, _progress
from .reading import paired_curriculum, question_batch
from .writer_probe import compare_writer


def _episodes(tokenizer, seed, batch_size):
    examples, held_out = paired_curriculum(seed)
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    suffixes = [encode(suffix) for suffix in ("\nAnswer:", "\nShort answer:")]
    buckets = defaultdict(list)
    for index, example in enumerate(examples):
        cue = [bos] + encode(example.prompt.removesuffix("\nAnswer:"))
        answers = [encode(" " + item.answers[0]) + [eos] for item in (example, examples[index ^ 1])]
        buckets[len(cue)].append((cue, answers))

    def batches():
        rng = random.Random(seed + 2)
        while True:
            grouped = []
            for same_width in buckets.values():
                rng.shuffle(same_width)
                grouped.extend(same_width[i:i + batch_size] for i in range(0, len(same_width), batch_size))
            rng.shuffle(grouped)
            for group in grouped:
                yield group, rng.choice(suffixes)

    return batches(), held_out


def _answer_losses(model, state, inputs, targets, events, vocabulary, pad):
    repeated = state.repeat_pairs()
    step = model.observe(inputs, events, repeated, update_memory=False)
    logits = model.speech_logits(step.hidden, vocabulary).float()
    losses = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=pad, reduction="none")
    return (losses.sum(dim=1) / (targets != pad).sum(dim=1)).view(-1, 2)


def _answer_objective(model, state, inputs, targets, events, vocabulary, pad):
    gold, alternative = _answer_losses(model, state, inputs, targets, events, vocabulary, pad).unbind(dim=1)
    return gold + 0.5 * F.softplus(gold - alternative)


def _contrasts(tokenizer, seed):
    """The two facts reverse roles but the subsequent question is identical."""
    examples, _ = paired_curriculum(seed)
    rng = random.Random(seed + 2)
    order = list(range(0, len(examples), 2))
    bos = tokenizer.token_to_id("<bos>")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    while True:
        rng.shuffle(order)
        for index in order:
            pair = examples[index:index + 2]
            facts = [[bos] + encode(q.passage) for q in pair]
            question = [bos] + encode(f"Question: {pair[0].question}\nPassage:\nAnswer:")
            answers = [encode(" " + q.answers[0]) for q in pair]
            prompts = [[bos] + encode(q.prompt) for q in pair]
            yield facts, question, answers, prompts


def _useful(baseline, edited, blank, threshold=0.001):
    # Require both an absolute improvement and evidence specific to the fact.
    margin = edited[:, 1] - edited[:, 0]
    gain = baseline[:, 0] - edited[:, 0]
    advantage = margin - (baseline[:, 1] - baseline[:, 0])
    return (gain > threshold) & (advantage > threshold) & (margin.sum() > threshold) & ~blank


class WriterTrainer:
    def __init__(self, model, tokenizer, *, learning_rate, seed, batch_size):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("The writer learning rate must be positive and finite.")
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.tokens.weight.device
        self.pad = tokenizer.token_to_id("<pad>")
        self.vocabulary = tokenizer.get_vocab_size()
        self.batches, self.held_out = _episodes(tokenizer, seed, batch_size)
        self.lessons = []
        self.contrasts = _contrasts(tokenizer, seed) if isinstance(model, CustomSerena) else None
        self.parameters = {name: value for name, value in model.named_parameters() if is_writer_parameter(name)}
        for value in self.parameters.values():
            value.data = value.data.float()
        self.set_trainable(True)
        self.optimizer = torch.optim.AdamW(self.parameters.values(), lr=learning_rate, foreach=False)

    def set_trainable(self, enabled):
        for value in self.parameters.values():
            value.requires_grad_(enabled)

    def _contrast_step(self):
        facts, question, answers, prompts = next(self.contrasts)
        model = self.model
        device = self.device
        events = torch.full((2,), Event.SPEECH, device=device)
        eos = self.tokenizer.token_to_id("<eos>")
        # EOS cannot earn a content reward. Both probes start afresh except for fast weights.
        records = [(None, question, answers[i ^ j]) for i in range(2) for j in range(2)]
        x, y = question_batch(records, self.pad, device)
        empty = model.initial_state(2)

        def probe(state):
            step = model.observe(x, events.repeat_interleave(2), state.repeat_pairs(), update_memory=False)
            logits = model.speech_logits(step.hidden, self.vocabulary).float()
            errors = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=self.pad, reduction="none")
            scores = (errors.sum(1) / y.ne(self.pad).sum(1)).view(2, 2)
            first = logits[::2, len(question) - 1]
            return scores, first, logits[::2]

        self.optimizer.zero_grad(set_to_none=True)
        with _precision(device):
            with torch.no_grad():
                cues = [model.observe(torch.tensor([fact], device=device), events[:1],
                                       model.initial_state(1), update_memory=False) for fact in facts]
                baseline, _, _ = probe(empty)
            address = torch.cat([cue.memory_address for cue in cues])
            skill = torch.cat([cue.skill for cue in cues])
            # Recompute just the subconscious transition with gradients. Its
            # inputs come from frozen observations with zero expected latent.
            prior = torch.cat([cue.editor_context for cue in cues])
            hidden = torch.cat([cue.hidden[:, -1] for cue in cues])
            error = torch.cat([cue.observed_latent for cue in cues]).to(hidden.dtype)
            evidence = model.core_to_subconscious(torch.cat((hidden, error), dim=-1))
            context = model.consolidate(evidence, prior) + 0.25 * address
            key = F.normalize(model.memory_key(address).float(), dim=-1)
            memory, _, gate = model.propose_memory(empty.fast_weights, skill, key, context, events, explore=True)
            edited, first, teacher = probe(replace(empty, fast_weights=memory))
            best = first.detach().argmax(-1)
            blank = torch.stack([best.eq(self.tokenizer.token_to_id(t))
                                 for t in ("<pad>", "<bos>", "<eos>")]).any(0)
            useful = _useful(baseline, edited.detach(), blank)
            gate_loss = F.binary_cross_entropy_with_logits(gate, useful.float())
            # Opposite foils cancel a global preference for a single answer.
            gap = edited[:, 1] - edited[:, 0]
            specificity = F.softplus(-10 * gap.mean()) / 10
            distinct = F.relu(F.cosine_similarity(memory[0].flatten(), memory[1].flatten(), dim=0) - 0.8)
            loss = (edited[:, 0].mean() + specificity + 0.05 * distinct + 0.15 * gate_loss
                    + 0.1 * first.softmax(-1)[:, eos].mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters.values(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.lessons = []
        for i, prompt in enumerate(prompts):
            # Sleep sees the original passage to avoid teaching contradictory
            # answers as unconditional facts. Distill only useful writer outputs.
            a = answers[i]
            soft = teacher[i, len(question)-1:len(question)-1+len(a)] if useful[i] else None
            self.lessons.append((torch.tensor(prompt + a[:-1]),
                                 torch.tensor([self.pad] * (len(prompt)-1) + a),
                                 float(baseline[i, 0]), "writer", soft))
        return float((baseline[:, 0] - edited.detach()[:, 0]).mean()), float(gate_loss.detach())

    def step(self):
        if self.contrasts is not None:
            return self._contrast_step()
        episodes, suffix = next(self.batches)
        cue_ids = torch.tensor([cue for cue, _ in episodes], device=self.device)
        events = torch.full((len(episodes),), Event.SPEECH, device=self.device)
        labels = [(None, suffix, answer) for _, answers in episodes for answer in answers]
        inputs, targets = question_batch(labels, self.pad, self.device)
        probe_events = events.repeat_interleave(2)
        self.optimizer.zero_grad(set_to_none=True)
        with _precision(self.device):
            # The candidate and control inherit identical recurrent and subconscious state.
            with torch.no_grad():
                cue = self.model.observe(cue_ids, events, self.model.initial_state(len(episodes)), update_memory=False)
                baseline = _answer_objective(self.model, cue.state, inputs, targets, probe_events,
                                             self.vocabulary, self.pad)
            key = F.normalize(self.model.memory_key(cue.memory_address).float(), dim=-1)
            memory, _, gate = self.model.propose_memory(cue.state.fast_weights, cue.skill, key,
                                                       cue.state.subconscious, events, explore=True)
            edited = _answer_objective(self.model, replace(cue.state, fast_weights=memory), inputs, targets,
                                      probe_events, self.vocabulary, self.pad)
            # Explore at a fixed strength so a skeptical gate still sees evidence.
            gain = baseline - edited.detach()
            utility_target = (gain > 0.001).to(gate.dtype)
            gate_loss = F.binary_cross_entropy_with_logits(gate, utility_target)
            loss = (edited - baseline).mean() + 0.15 * gate_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters.values(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return float(gain.mean().item()), float(gate_loss.detach().item())

    def evaluate(self):
        return compare_writer(self.model, self.tokenizer, self.held_out, min_gain=0.001)

    def save(self, path):
        save_file({name: value.detach().cpu() for name, value in self.parameters.items()}, path)


def train_writer(checkpoint, language, output, *, steps, batch_size, learning_rate, device, seed):
    if output.exists():
        raise ValueError(f"A writer run already exists at {output}.")
    parent = _overlay_report(checkpoint, language)
    device = _device(device)
    _progress(f"Loading Serena for {steps} counterfactual writer steps on {device}.")
    model, _ = load_checkpoint(checkpoint, device)
    if device.type == "cpu":
        model.float()
    _apply_language_weights(model, language)
    model.eval().requires_grad_(False)
    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    trainer = WriterTrainer(model, tokenizer, learning_rate=learning_rate, seed=seed, batch_size=batch_size)
    _progress("Scoring the starting writer on held-out question pairs.")
    before = trainer.evaluate()
    start = time.monotonic()
    recent = []
    for step in range(1, steps + 1):
        recent.append(trainer.step())
        if step in (1, 5) or step % 25 == 0 or step == steps:
            gain, gate_loss = (sum(values) / len(recent) for values in zip(*recent))
            recent.clear()
            _progress(f"Writer step {step}/{steps} | answer gain {gain:+.4f} | gate loss {gate_loss:.3f}")
    seconds = time.monotonic() - start
    _progress("Scoring the trained writer and checking rollback.")
    after = trainer.evaluate()
    report = {
        "base_id": parent["base_id"], "length": parent["length"], "seed": parent["seed"],
        "language_run": str(language.resolve()), "writer_training": {
            "steps": steps, "seconds": seconds, "batch_size": batch_size, "learning_rate": learning_rate, "seed": seed,
            "parameters": sum(value.numel() for value in trainer.parameters.values()), "before": before, "after": after,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".writer-") as directory:
        staging = Path(directory)
        copy_groups(language, staging)
        for name in ("language.safetensors", "tokenizer.json"):
            copyfile(language / name, staging / name)
        trainer.save(staging / "writer.safetensors")
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(output)
    return {"directory": str(output.resolve()), "steps": steps, "seconds": seconds,
            "before": before["scores"], "after": after["scores"], "passed": after["passed"]}
