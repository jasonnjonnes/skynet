"""Train and sample the speech path of a custom Serena checkpoint."""

from collections import defaultdict, deque
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import count
import json
import math
from pathlib import Path
import random
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
import time

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from .learning import LanguageUpdate
from .plasticity import load_groups, save_groups
from .custom import REGIONS, CustomSerena, Event, is_writer_parameter
from .custom_io import fit_tokenizer, load_checkpoint
from .reasoning import reasoning_loss
from .reading import encoded_questions, paired_curriculum, question_batch, reading_questions, score_answers


PROMPTS = ("Once upon a time,", "One day, a little girl")


def _stories(path):
    return list(dict.fromkeys(
        line for raw in path.read_text(encoding="utf-8-sig").splitlines()
        if (line := " ".join(raw.split()))
    ))


def _windows(stories, tokenizer, length):
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    pad = tokenizer.token_to_id("<pad>")
    windows = []
    for encoding in tokenizer.encode_batch(stories, add_special_tokens=False):
        ids = encoding.ids + [eos]
        for offset in range(0, len(ids), length):
            targets = ids[offset:offset + length]
            windows.append([bos] + targets + [pad] * (length - len(targets)))
    return torch.tensor(windows, dtype=torch.long)


def _transition(name):
    return name.startswith(("reconsider.", "predictor."))


def _trainable(name):
    if _transition(name):
        return True
    if name.startswith(("tokens.", "event_type.", "final_norm.", "context_input.", "prediction_input.", "error_input.", "reasoner.")):
        return True
    if name.startswith("blocks."):
        component = name.split(".")[2]
        return component != "skills" or ".lora_" in name
    return False


def _device(option):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if option == "auto":
        option = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(option)


def _precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False) if device.type == "cuda" else nullcontext()


def _logits(model, tokens, vocabulary, state=None, core_edits=None, *, valid=None, targets=None, pad=-100):
    event = torch.full(tokens.shape[:1], Event.SPEECH, device=tokens.device)
    regional = isinstance(model, CustomSerena)
    options = {"valid": valid} if regional and valid is not None else {}
    if state is None:
        state = model.initial_state(tokens.shape[0])
        if regional:
            # No prior event to mix. Skip the extra feedback computation.
            options["handoff"] = "direct"
    step = model.observe(tokens, event, state, update_memory=False, core_edits=core_edits, **options)
    logits = model.speech_logits(step.hidden, vocabulary).float()
    if targets is not None:
        if valid is None:
            raise ValueError("Training requires a validity mask")
        review = reasoning_loss(step.reasoning, model.speech_logits, targets, vocabulary=vocabulary, ignore_index=pad)
        return logits, step.routing_loss if regional else logits.new_zeros(()), step.activity, review, step.reasoning
    if valid is not None:
        return logits, step.routing_loss if regional else logits.new_zeros(()), step.activity
    return logits


@torch.inference_mode()
def _score(model, windows, tokenizer, batch_size):
    device = model.tokens.weight.device
    vocab = tokenizer.get_vocab_size()
    pad = tokenizer.token_to_id("<pad>")
    total, correct, count = 0.0, 0, 0
    with _precision(device):
        for batch in windows.split(batch_size):
            inputs, targets = batch[:, :-1].to(device), batch[:, 1:].to(device)
            logits = _logits(model, inputs, vocab)
            total += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=pad, reduction="sum").item()
            mask = targets != pad
            correct += ((logits.argmax(dim=-1) == targets) & mask).sum().item()
            count += mask.sum().item()
    return {"tokens": count, "loss": total / count, "perplexity": math.exp(total / count), "accuracy": correct / count}


@torch.inference_mode()
def _samples(model, tokenizer, prompts, *, new_tokens, length, seed, editor=None):
    device = model.tokens.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    vocab = tokenizer.get_vocab_size()
    bos, eos = (tokenizer.token_to_id(token) for token in ("<bos>", "<eos>"))
    blocked = [tokenizer.token_to_id(token) for token in ("<pad>", "<bos>", "<unk>")]
    samples = []
    with _precision(device):
        for prompt in prompts:
            prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
            generated = []
            edits = None
            selected = None
            if editor is not None:
                plan_prefix = [bos] + prefix[-(length - 1):]
                choice = editor.plan(model, [plan_prefix], tokenizer.token_to_id("<pad>"))
                selected = int(choice[0].item())
                edits = editor.edits(choice)
            for _ in range(new_tokens):
                ids = [bos] + (prefix + generated)[-(length - 1):]
                inputs = torch.tensor([ids], device=device)
                scores = _logits(model, inputs, vocab, core_edits=edits)[0, -1]
                scores[blocked] = -torch.inf
                values, indices = scores.topk(min(20, vocab))
                pick = torch.multinomial((values / 0.8).softmax(dim=-1), 1, generator=generator)
                token = indices[pick].item()
                if token == eos:
                    break
                generated.append(token)
            sample = {"prompt": prompt, "text": tokenizer.decode(prefix + generated), "new_tokens": len(generated)}
            if selected is not None:
                sample["edit_layer_zero_indexed"] = editor.layers[selected] if selected >= 0 else None
            samples.append(sample)
    return samples


def _base_id(path):
    digest = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        digest.update((path / name).read_bytes())
    if (path / "base.json").is_file():
        digest.update((path / "base.json").read_bytes())
    return digest.hexdigest()


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def _overlay_report(checkpoint, language):
    report = json.loads((language / "report.json").read_text(encoding="utf-8"))
    if report["base_id"] != _base_id(checkpoint):
        raise ValueError("The language weights were trained on a different base checkpoint.")
    if (report.get("writer_training") or report.get("writer_overlay")) and not (language / "writer.safetensors").is_file():
        raise ValueError("The saved language run is missing its writer weights.")
    if report.get("regional_groups") and not (language / "groups/index.json").is_file():
        raise ValueError("The saved language run is missing its regional weights.")
    return report


def _apply_language_weights(model, language):
    parameters = dict(model.named_parameters())
    _apply_overlay(parameters, language / "language.safetensors", _trainable,
                   allow_pre_loop=getattr(model, "upgraded_reasoner", False))
    load_groups(model, language)
    writer = language / "writer.safetensors"
    if writer.is_file():
        _apply_overlay(parameters, writer, is_writer_parameter)


def _apply_overlay(parameters, path, included, *, allow_pre_loop=False):
    weights = load_file(path, device="cpu")
    expected = {name for name in parameters if included(name)}
    if included is is_writer_parameter and not any(
            k.startswith(("core_to_subconscious.", "consolidate.")) for k in weights):
        # Older overlays only trained the memory projections and gate.
        expected = {k for k in expected if not k.startswith(("core_to_subconscious.", "consolidate."))}
    if included is _trainable and not any(_transition(k) for k in weights):
        # Older language overlays kept both transition modules in the base.
        expected = {k for k in expected if not _transition(k)}
    if allow_pre_loop and not any(k.startswith("reasoner.") for k in weights):
        expected = {name for name in expected if not name.startswith("reasoner.")}
    if weights.keys() != expected or any(
        value.shape != parameters[name].shape for name, value in weights.items()
    ):
        raise ValueError(f"Unexpected parameter names or shapes in {path.name}.")
    for name, value in weights.items():
        parameters[name].data = value.to(parameters[name].device)


def _batch_indices(size, batch_size, rng):
    order = list(range(size))
    while True:
        rng.shuffle(order)
        for offset in range(0, size, batch_size):
            yield order[offset:offset + batch_size]


def _reading_data(paths, tokenizer, length, seed):
    train, validation = paths
    train_text, test_text = list(reading_questions(train)), list(reading_questions(validation))
    test_passages = {item.passage for item in test_text}
    train_text = [item for item in train_text if item.passage not in test_passages]
    rng = random.Random(seed)
    rng.shuffle(train_text)
    rng.shuffle(test_text)
    train_pairs, test_pairs = paired_curriculum(seed)
    paired = encoded_questions(train_pairs, tokenizer, length=length, limit=None)
    natural = encoded_questions(train_text, tokenizer, length=length, limit=16000)
    held_pairs = encoded_questions(test_pairs, tokenizer, length=length, limit=None)
    test_by_family = defaultdict(list)
    for item in test_text:
        test_by_family[item.family].append(item)
    held_natural = [record for items in test_by_family.values()
                    for record in encoded_questions(items, tokenizer, length=length, limit=64)]
    if not paired or not natural or len(held_pairs) != len(test_pairs) or not held_natural:
        raise ValueError("Increase the reading length so short passages and questions fit in both splits.")
    natural_stream = "comprehension" if train.suffix.lower() == ".jsonl" else "squad"
    return {"paired": paired, natural_stream: natural}, held_pairs + held_natural


@torch.inference_mode()
def _greedy_answers(model, tokenizer, prefixes, *, length, state=None, max_new_tokens=13, core_edits=None):
    device = model.tokens.weight.device
    vocab = tokenizer.get_vocab_size()
    pad, bos, eos, unk = (tokenizer.token_to_id(token) for token in ("<pad>", "<bos>", "<eos>", "<unk>"))
    prefixes = [list(prefix) for prefix in prefixes]
    starts = [len(prefix) for prefix in prefixes]
    done = [False] * len(prefixes)
    with _precision(device):
        for _ in range(max_new_tokens):
            sizes = [len(prefix) for prefix in prefixes]
            width = max(sizes)
            ids = torch.tensor([prefix + [pad] * (width - size) for prefix, size in zip(prefixes, sizes)],
                               device=device)
            scores = _logits(model, ids, vocab, state, core_edits)[
                range(len(prefixes)), torch.tensor(sizes, device=device) - 1
            ]
            scores[:, [pad, bos, unk]] = -torch.inf
            for index, token in enumerate(scores.argmax(dim=-1).tolist()):
                if token == eos or sizes[index] >= length + 1:
                    done[index] = True
                if not done[index]:
                    prefixes[index].append(token)
            if all(done):
                break
    return [tokenizer.decode(prefix[start:]).strip() for prefix, start in zip(prefixes, starts)]


def _read(model, tokenizer, records, batch_size, length):
    guesses = []
    for offset in range(0, len(records), batch_size):
        prefixes = [prefix for _, prefix, _ in records[offset:offset + batch_size]]
        guesses.extend(_greedy_answers(model, tokenizer, prefixes, length=length))
    return score_answers(records, guesses)


def _save_training_checkpoint(directory, step, elapsed, parameters, tokenizer_path, base_id,
                              token_counts, writer, continue_from, learner, length, held_out, seed,
                              integrated=None):
    target = directory / f"step-{step:08d}"
    with TemporaryDirectory(dir=directory, prefix=".saving-") as temporary:
        staging = Path(temporary)
        save_groups(learner.model, staging)
        save_file({name: value.detach().cpu() for name, value in parameters.items()}, staging / "language.safetensors")
        copyfile(tokenizer_path, staging / "tokenizer.json")
        if integrated is not None:
            from .base_training import save_feedback
            save_feedback(integrated, staging)
        if writer:
            writer.save(staging / "writer.safetensors")
        elif continue_from and (continue_from / "writer.safetensors").is_file():
            copyfile(continue_from / "writer.safetensors", staging / "writer.safetensors")
        metadata = {"length": length, "seed": seed, "learning": learner.report(), "held_out": held_out,
                    "regional_groups": len(getattr(learner.model, "changed_groups", ())), "base_id": base_id, "steps": step, "training_seconds": elapsed,
                    "training_tokens": sum(token_counts.values()),
                    "writer_overlay": (staging / "writer.safetensors").is_file()}
        (staging / "report.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(target)
    _progress(f"Saved checkpoint {target}")


def train_language(checkpoint, train_path, validation_path, output, *, steps, length,
                   batch_size, vocab_size, learning_rate, device, seed, evaluation_windows,
                   continue_from=None, reading_paths=None, reading_length=128,
                   writer_every=None, writer_learning_rate=0.003, hours=None, checkpoint_minutes=30,
                   plastic_groups=4, rotation_interval=8, sleep_every=64, lookahead=False,
                   token_limit=128, quick_eval=False, dialogue_paths=None, fused_scan=False, event_length=0,
                   event_bank=None):
    if event_bank is not None and (not continue_from or event_length != 64 or length < 128):
        raise ValueError("An event bank requires its original overlay and two or more 64-token events")
    if event_length and not 0 < event_length < length:
        raise ValueError("Event length must be positive and smaller than the training window")
    if plastic_groups < 0 or sleep_every < 0 or token_limit < 1:
        raise ValueError("Invalid regional budget, sleep interval or token limit.")
    torch.manual_seed(seed)
    if length < 2 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Language training needs a sequence length of at least two and a positive finite learning rate.")
    if output.exists():
        raise ValueError(f"A language run already exists at {output}.")
    if hours is not None and (steps is not None or not math.isfinite(hours) or hours <= 0
                              or not math.isfinite(checkpoint_minutes) or checkpoint_minutes <= 0):
        raise ValueError("Timed training requires positive finite hours and checkpoint minutes in place of steps.")
    if hours is None and (steps is None or steps < 1):
        raise ValueError("Provide a positive number of training steps.")
    if writer_every is not None and (writer_every <= 0 or (steps is not None and writer_every > steps)):
        raise ValueError("The writer interval must fit within the number of language training steps.")
    previous = _overlay_report(checkpoint, continue_from) if continue_from else None
    complete = (checkpoint / "base.json").is_file()
    device = _device(device)
    randomizer = random.Random(seed)
    training_stories = _stories(train_path)
    training_set = set(training_stories)
    dialogue = []
    if dialogue_paths:
        dialogue = _stories(dialogue_paths[0])
        training_set.update(dialogue)
    validation_stories = [story for story in _stories(validation_path) if story not in training_set]
    if not training_stories or not validation_stories:
        raise ValueError("Provide nonempty training and held-out validation stories, one per line.")

    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoints = None
    if hours is not None:
        checkpoints = output.with_name(output.name + "-checkpoints")
        checkpoints.mkdir()
    with TemporaryDirectory(dir=output.parent, prefix=".language-") as directory:
        staging = Path(directory)
        tokenizer_path = staging / "tokenizer.json"
        if continue_from:
            copyfile(continue_from / "tokenizer.json", tokenizer_path)
        elif complete:
            copyfile(checkpoint / "tokenizer.json", tokenizer_path)
        else:
            fit_tokenizer([train_path], tokenizer_path, vocab_size=vocab_size)
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        vocabulary = tokenizer.get_vocab_size()
        training = _windows(training_stories, tokenizer, length)
        validation = _windows(validation_stories, tokenizer, length)
        def sample(windows, count):
            return windows[randomizer.sample(range(len(windows)), min(count, len(windows)))]
        if dialogue_paths:
            held = [row for row in _stories(dialogue_paths[1]) if row not in training_set]
            if not dialogue or not held or evaluation_windows < 2:
                raise ValueError("Provide distinct conversation splits and at least two evaluation windows.")
            conversation = _windows(dialogue, tokenizer, length)
            held = _windows(held, tokenizer, length)
            validation = torch.cat([sample(validation, (evaluation_windows + 1) // 2),
                                    sample(held, evaluation_windows // 2)])
            # Shared greetings can generate identical windows even across distinct documents.
            exclude = set(map(tuple, validation.tolist()))
            def disjoint(windows):
                keep = [i for i, row in enumerate(windows.tolist()) if tuple(row) not in exclude]
                return windows[keep]
            conversation, training = disjoint(conversation), disjoint(training)
        else:
            validation = sample(validation, evaluation_windows)
        reading, held_out_reading = _reading_data(reading_paths, tokenizer, reading_length, seed) if reading_paths else ({}, [])
        budget = f"{hours:g} hours" if hours is not None else f"{steps} steps"
        _progress(f"Loading Serena for {budget} on {device} ({len(training):,} training windows).")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        bank = None
        if event_bank is not None:
            from .event_bank import EventBank
            bank = EventBank.from_cache(event_bank, continue_from, device)
            if bank.target.table.size(0) != vocabulary:
                raise ValueError("Event bank uses a different vocabulary")
        integrated = None
        if complete:
            from .base import load_base
            from .base_training import restore_feedback, save_feedback, review_training
            integrated = load_base(checkpoint, device=device)
            model, base = integrated.core, integrated.metadata
            if tokenizer.to_str() != integrated.tokenizer.to_str():
                raise ValueError("A continued generation requires its original tokenizer")
        else:
            model, base = load_checkpoint(checkpoint, device)
        if event_length and device.type == "cuda":
            # Leave space for the display on a shared desktop GPU.
            torch.cuda.set_per_process_memory_fraction(0.89, torch.cuda.current_device())
        if vocabulary > model.config.vocab_size:
            raise ValueError(f"The trained tokenizer has {vocabulary} tokens and the model supports {model.config.vocab_size}.")
        if device.type == "cpu" and not complete:
            model.float()
        if continue_from:
            _apply_language_weights(model, continue_from)
            if complete:
                restore_feedback(integrated, continue_from)
        learner = LanguageUpdate(model, learning_rate, groups=plastic_groups, interval=rotation_interval,
                                 sleep_every=sleep_every, lookahead=lookahead, seed=seed, token_limit=token_limit,
                                 vocabulary=vocabulary, fused_scan=fused_scan, event_length=event_length,
                                 event_bank=bank)
        parameters = learner.params
        writer = None
        if writer_every:
            from .writer_training import WriterTrainer

            writer = WriterTrainer(model, tokenizer, learning_rate=writer_learning_rate,
                                   seed=seed, batch_size=batch_size)
            writer.set_trainable(False)
            if event_length:
                learner.share_writer(writer)
        model.eval()
        before = _score(model, validation, tokenizer, batch_size)
        _progress(f"Initial held-out loss {before['loss']:.3f}.")
        initial_samples = [] if quick_eval else _samples(model, tokenizer, PROMPTS, new_tokens=24, length=length, seed=seed)
        writer_before = reading_before = None
        if reading and not quick_eval:
            _progress("Scoring open-ended answers before training.")
            reading_before = _read(model, tokenizer, held_out_reading, batch_size, reading_length)
        if writer and not quick_eval:
            _progress("Scoring the starting subconscious on held-out memory writes.")
            writer_before = writer.evaluate()

        pad = tokenizer.token_to_id("<pad>")
        sources = {"story": training, **reading}
        if dialogue_paths:
            sources["dialogue"] = conversation
        # Resume with fresh sample order, retaining the original held-out split.
        order_seed = seed
        if event_length and previous:
            order_seed += int(previous.get("steps", 0))
            randomizer.seed(order_seed)
        batches = {name: _batch_indices(
            len(examples), batch_size, random.Random(randomizer.randrange(2**32)) if reading else randomizer,
        )
                   for name, examples in sources.items()}
        if "comprehension" in reading:
            schedule = ("story", "comprehension", "story", "comprehension", "story",
                        "paired", "story", "comprehension", "story", "comprehension")
        elif reading:
            schedule = ("story", "paired", "squad", "story", "paired", "squad", "story", "paired", "story", "squad")
        else:
            schedule = ("story",)
        if dialogue_paths:
            schedule = ("dialogue", "story", "dialogue", "story", "dialogue", "story", "dialogue", "story")
            if reading:
                natural = "comprehension" if "comprehension" in reading else "squad"
                schedule = schedule[:3] + ("paired",) + schedule[3:6] + (natural,) + schedule[6:]
        losses = {name: deque(maxlen=25) for name in sources}
        token_counts = dict.fromkeys(sources, 0)
        previous_elapsed = 0.
        previous_targets = 0
        start = time.monotonic()
        duration = hours * 3600 if hours is not None else None
        if duration is not None:
            interval = checkpoint_minutes * 60
            next_checkpoint = interval
            base_id = _base_id(checkpoint)
            end = datetime.now(timezone.utc) + timedelta(seconds=duration)
            _progress(f"Timed updates started. Training deadline {end.isoformat(timespec='seconds')}")
        model.train()
        writer_updates = 0
        latest_story = None
        feedback_updates = 0
        feedback = None
        updates = count(1) if duration is not None else range(1, steps + 1)
        for step in updates:
            task = schedule[(step - 1) % len(schedule)]
            indices = next(batches[task])
            if task in ("story", "dialogue"):
                batch = sources[task][indices].to(device)
                if complete:
                    latest_story = batch
                inputs, targets = batch[:, :-1], batch[:, 1:]
            else:
                inputs, targets = question_batch([sources[task][index] for index in indices], pad, device)
            token_counts[task] += (targets != pad).sum().item()
            loss = learner.update(inputs, targets, vocabulary, pad, task)
            losses[task].append(loss)
            if writer and step % writer_every == 0:
                learner.optimizer.zero_grad(set_to_none=True)
                learner.trainable(False)
                writer.set_trainable(True)
                gain, gate_loss = writer.step()
                writer.set_trainable(False)
                learner.trainable(True)
                if learner.replay:
                    for lesson in writer.lessons:
                        learner.replay.add(*lesson)
                writer_updates += 1
                if writer_updates == 1 or writer_updates % 25 == 0:
                    _progress(f"Writer step {writer_updates} | answer gain {gain:+.4f} | gate loss {gate_loss:.3f}")
            elapsed = time.monotonic() - start
            finished = elapsed >= duration if duration is not None else step == steps
            if complete and latest_story is not None and sleep_every and (finished or step % sleep_every == 0):
                feedback = review_training(integrated, latest_story, pad)
                feedback_updates += feedback["writer_steps"]
                latest_story = None
                elapsed = time.monotonic() - start
                finished = elapsed >= duration if duration is not None else step == steps
            log_every = 100 if duration is not None else 25
            if step in (1, 5, 25, 50) or step % log_every == 0 or finished:
                summary = ", ".join(f"{name} {sum(values) / len(values):.3f}" for name, values in losses.items() if values)
                progress = str(step) if duration is not None else f"{step}/{steps}"
                if learner.budget:
                    stats = learner.budget.stats()
                    summary += f" | changed {stats['modified']} | groups {stats['visited']}/{stats['groups']}"
                if learner.event_length:
                    summary += learner.event_progress()
                if learner.replay:
                    events = learner.replay.events
                    summary += f" | sleep accepted {sum(e['accepted'] for e in events)}/{len(events)}"
                current_targets = sum(token_counts.values())
                rate = (current_targets - previous_targets) / max(elapsed - previous_elapsed, 1e-9)
                summary += f" | recent {rate:.1f} targets/s"
                previous_elapsed, previous_targets = elapsed, current_targets
                if device.type == "cuda":
                    free, _ = torch.cuda.mem_get_info(device.index)
                    summary += (f" | peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
                                f" | reserved {torch.cuda.memory_reserved(device) / 2**30:.2f} GiB"
                                f" | free {free / 2**30:.2f} GiB")
                _progress(f"Step {progress} | loss {summary} | {sum(token_counts.values()):,} targets | {elapsed:.1f}s")
            if checkpoints is not None and (elapsed >= next_checkpoint or finished):
                model.eval()
                held_out = _score(model, validation, tokenizer, batch_size)
                model.train()
                _progress(f"Checkpoint held-out loss {held_out['loss']:.4f}, accuracy {held_out['accuracy']:.2%}")
                _save_training_checkpoint(checkpoints, step, elapsed, parameters, tokenizer_path, base_id,
                                          token_counts, writer, continue_from, learner, length, held_out, seed,
                                          integrated=integrated)
                next_checkpoint = (math.floor((time.monotonic() - start) / interval) + 1) * interval
            if finished:
                break
        training_seconds = time.monotonic() - start
        learner.optimizer.zero_grad(set_to_none=True)
        firing_counts, opportunities = learner.counts, learner.opportunities
        revision_counts = learner.revisions

        model.eval()
        after = held_out if checkpoints else _score(model, validation, tokenizer, batch_size)
        _progress(f"Final held-out loss {after['loss']:.3f}.")
        final_samples = [] if quick_eval else _samples(model, tokenizer, PROMPTS, new_tokens=24, length=length, seed=seed)
        save_groups(learner.model, staging)
        save_file({name: value.detach().cpu() for name, value in parameters.items()}, staging / "language.safetensors")
        report = {
            "learning": learner.report(), "regional_groups": len(getattr(model, "changed_groups", ())),
            "reading_paths": [str(p.resolve()) for p in reading_paths] if reading_paths else [],
            "quick_eval": quick_eval, "order_seed": order_seed, "schedule": schedule, "supervised_tokens_by_task": token_counts,
            "dialogue_paths": [str(p.resolve()) for p in dialogue_paths] if dialogue_paths else [],
            "base_id": _base_id(checkpoint), "base_training_steps": base["training_steps"],
            "parameters": base["parameters"], "trainable_parameters": sum(p.numel() for p in learner.optimized),
            "vocabulary": vocabulary, "seed": seed, "steps": step, "length": length, "batch_size": batch_size,
            "learning_rate": learning_rate, "training_tokens": sum(token_counts.values()), "training_seconds": training_seconds,
            "training_stories": len(training_stories), "validation_stories": len(validation_stories),
            "train_path": str(train_path.resolve()), "validation_path": str(validation_path.resolve()),
            "device": str(device), "before": before, "after": after, "before_samples": initial_samples,
            "after_samples": final_samples, "directory": str(output.resolve()),
        }
        if revision_counts is not None:
            report["tokens_by_revision_count"] = revision_counts.tolist()
        if firing_counts:
            report["activation_by_task"] = {}
            for task, counts in firing_counts.items():
                rates = counts.double() / opportunities[task].clamp_min(1)
                report["activation_by_task"][task] = {
                    "region_rates": dict(zip(REGIONS, rates.mean((0, 2)).tolist())),
                    "inactive_groups": int((counts == 0).sum().item()),
                    "rates_by_layer_region_group": rates.tolist(),
                }
        if event_bank is not None:
            report["event_bank"] = str(Path(event_bank).resolve())
        if previous:
            report["previous_run"] = str(continue_from.resolve())
        if checkpoints is not None:
            report["target_training_hours"] = hours
            report["checkpoints"] = str(checkpoints.resolve())
        if writer:
            _progress("Saving the trained subconscious.")
            writer.save(staging / "writer.safetensors")
            report["writer_training"] = {"steps": writer_updates, "interval": writer_every,
                                         "learning_rate": writer_learning_rate,
                                         "before": writer_before, "after": None if quick_eval else writer.evaluate()}
        elif continue_from and (continue_from / "writer.safetensors").is_file():
            copyfile(continue_from / "writer.safetensors", staging / "writer.safetensors")
            report["writer_overlay"] = True
        if reading:
            if not quick_eval:
                _progress("Scoring open-ended answers after training.")
            report["reading"] = {"length": reading_length, "training_examples": {name: len(items) for name, items in reading.items()},
                                 "supervised_tokens_by_task": token_counts, "before": reading_before,
                                 "after": None if quick_eval else _read(model, tokenizer, held_out_reading, batch_size, reading_length)}
        if device.type == "cuda":
            report["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if complete:
            learner.trainable(False)
            model.eval().requires_grad_(False)
            save_feedback(integrated, staging)
            integrated.metadata["training_steps"] += step
            report["native_feedback"] = dict(updates=feedback_updates, latest=feedback)
            report["generation"] = integrated.save(staging / "base")
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


def sample_language(checkpoint, language, prompts, *, new_tokens, device, use_editor=False):
    if language is None:
        from .base import load_base
        if use_editor:
            raise ValueError("The legacy editor requires its matching language overlay")
        base = load_base(checkpoint, device=device)
        return dict(identity=base.identity, samples=_samples(
            base.core, base.tokenizer, prompts or PROMPTS, new_tokens=new_tokens,
            length=128, seed=base.metadata.get("seed", 7)))
    report = _overlay_report(checkpoint, language)
    device = _device(device)
    model, _ = load_checkpoint(checkpoint, device)
    if device.type == "cpu":
        model.float()
    _apply_language_weights(model, language)
    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    model.eval()
    editor = None
    if use_editor:
        from .edit_training import load_editor

        editor = load_editor(model, language)
        if editor is None:
            raise ValueError("This checkpoint has no trained core editor.")
    length = max(report["length"], 224) if editor is not None else report["length"]
    return {"samples": _samples(model, tokenizer, prompts or PROMPTS, new_tokens=new_tokens, length=length,
                                seed=report["seed"], editor=editor)}
