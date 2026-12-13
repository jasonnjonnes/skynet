"""Continue Serena on prose, Python, math, and simulated tool use."""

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

from .plasticity import copy_groups
from .custom_io import load_checkpoint
from .language import (_apply_language_weights, _batch_indices, _device, _greedy_answers, _logits,
                       _overlay_report, _precision, _progress, _score, _stories, _trainable, _windows)
from .reading import question_batch
from .skill_tasks import (Example, Session, add_observation, code_passes, coding_tasks, demonstrations,
                          math_tasks, parse_integer, workflow_prompt, workflows)


def _gsm8k(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        item = json.loads(line)
        work, marker, answer = item["answer"].partition("####")
        if marker and parse_integer(answer) is not None:
            yield Example(f"Math: {item['question']}\nAnswer:", f" {work.strip()}\nFinal: {answer.strip()}")


def _encode(examples, tokenizer, length):
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    records = []
    for example in examples:
        prefix = [bos] + tokenizer.encode(example.prompt, add_special_tokens=False).ids
        target = tokenizer.encode(example.answer, add_special_tokens=False).ids + [eos]
        if len(prefix) + len(target) - 1 <= length:
            records.append((example, prefix, target))
    return records


def _data(data, tokenizer, seed):
    passages = _stories(data / "educational.txt")
    rng = random.Random(seed)
    rng.shuffle(passages)
    if len(passages) < 64:
        raise ValueError("Provide at least 64 distinct educational passages.")
    validation = _windows(passages[:32], tokenizer, 96)
    validation = validation[rng.sample(range(len(validation)), min(128, len(validation)))]
    mbpp = json.loads((data / "mbpp-train.json").read_text(encoding="utf-8-sig"))
    sets = {
        "prose": _windows(passages[32:], tokenizer, 96),
        "python": _encode((task.example for task in coding_tasks(seed, 960, held_out=False)), tokenizer, 160),
        "mbpp": _encode((Example(f"Python task: {row['text']}\nCode:\n", row["code"]) for row in mbpp), tokenizer, 192),
        "math": _encode(math_tasks(seed, 3600, held_out=False), tokenizer, 160),
        "gsm8k": _encode(_gsm8k(data / "gsm8k-train.jsonl"), tokenizer, 192),
        "workflow": _encode((example for task in workflows(seed, 1200, held_out=False)
                             for example in demonstrations(task)), tokenizer, 224),
    }
    if any(len(records) == 0 for records in sets.values()):
        raise ValueError("A pilot training stream has no examples within its sequence limit.")
    public_test = list(_gsm8k(data / "gsm8k-test.jsonl"))
    rng.shuffle(public_test)
    evaluation = {
        "python": coding_tasks(seed + 50, 24, held_out=True),
        "math": math_tasks(seed + 50, 24, held_out=True),
        "gsm8k": [example for example in public_test if len(tokenizer.encode(example.prompt).ids) <= 96][:12],
        "workflow": workflows(seed + 50, 16, held_out=True),
    }
    return sets, validation, evaluation


def _generate(model, tokenizer, prompts, limit, *, editor=None, routes=None):
    bos = tokenizer.token_to_id("<bos>")
    answers = []
    for offset in range(0, len(prompts), 8):
        prefixes = [[bos] + tokenizer.encode(prompt, add_special_tokens=False).ids
                    for prompt in prompts[offset:offset + 8]]
        edits = None
        if editor is not None:
            choices = editor.plan(model, prefixes, tokenizer.token_to_id("<pad>"))
            edits = editor.edits(choices)
            if routes is not None:
                routes.extend(choices.tolist())
        answers.extend(_greedy_answers(model, tokenizer, prefixes, length=max(map(len, prefixes)) + limit,
                                       max_new_tokens=limit, core_edits=edits))
    return answers


def _workflow_eval(model, tokenizer, tasks, *, editor=None):
    prompts = [workflow_prompt(task) for task in tasks]
    sessions = [Session(task) for task in tasks]
    traces = [[] for _ in tasks]
    routes = []
    for _ in range(6):
        pending = [index for index, session in enumerate(sessions) if not session.done]
        if not pending:
            break
        outputs = _generate(model, tokenizer, [prompts[index] for index in pending], 18,
                            editor=editor, routes=routes)
        for index, output in zip(pending, outputs):
            action = output.partition("\n")[0].strip()
            observation = sessions[index].apply(action)
            traces[index].append({"action": action, "observation": observation})
            prompts[index] = add_observation(prompts[index], action, observation)
    return {
        "cases": len(tasks), "completed": sum(session.success for session in sessions),
        "read_correct_file": sum(session.read for session in sessions),
        "correct_calculation": sum(session.calculation_correct for session in sessions),
        "routes": routes,
        "traces": [{"goal": task.goal, "success": session.success, "steps": trace}
                   for task, session, trace in zip(tasks, sessions, traces)],
    }


def evaluate(model, tokenizer, validation, tests, batch_size, *, editor=None):
    model.eval()
    result = {"prose": _score(model, validation, tokenizer, batch_size)}
    code = tests["python"]
    code_routes = []
    guesses = _generate(model, tokenizer, [task.example.prompt for task in code], 24,
                        editor=editor, routes=code_routes)
    code_trials = [{"prompt": task.example.prompt, "generated": generated, "passed": code_passes(task, generated)}
                   for task, generated in zip(code, guesses)]
    result["python"] = {"cases": len(code), "passed": sum(trial["passed"] for trial in code_trials),
                        "trials": code_trials, "routes": code_routes}
    for kind, limit in (("math", 16), ("gsm8k", 64)):
        cases = tests[kind]
        routes = []
        guesses = _generate(model, tokenizer, [example.prompt for example in cases], limit, editor=editor, routes=routes)
        trials = [{"prompt": item.prompt, "generated": guess, "expected": parse_integer(item.answer),
                   "correct": parse_integer(guess) == parse_integer(item.answer)}
                  for item, guess in zip(cases, guesses)]
        result[kind] = {"cases": len(cases), "correct": sum(trial["correct"] for trial in trials),
                        "trials": trials, "routes": routes}
    result["workflow"] = _workflow_eval(model, tokenizer, tests["workflow"], editor=editor)
    return result


def train_skills(checkpoint, language, data, output, *, steps, batch_size, learning_rate, device, seed):
    if output.exists():
        raise ValueError(f"A skills run already exists at {output}.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("The skills learning rate must be positive and finite.")
    source = _overlay_report(checkpoint, language)
    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    streams, validation, tests = _data(data, tokenizer, seed)
    device = _device(device)
    _progress(f"Loading Serena for {steps} mixed skills steps on {device}.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, metadata = load_checkpoint(checkpoint, device)
    if device.type == "cpu":
        model.float()
    _apply_language_weights(model, language)
    prefixes = tuple(f"blocks.{layer}." for layer in range(max(0, model.config.layers - 4), model.config.layers))
    saved = {name: parameter for name, parameter in model.named_parameters() if _trainable(name)}
    trainable = set()
    for name, parameter in model.named_parameters():
        enabled = name in saved and (name.startswith(prefixes) or name.startswith(("final_norm.", "reasoner.")))
        parameter.requires_grad_(enabled)
        if enabled:
            parameter.data = parameter.data.float()
            trainable.add(name)
    optimizer = torch.optim.AdamW([saved[name] for name in saved if name in trainable], lr=learning_rate, foreach=True)
    _progress("Scoring open-ended math, Python, and tool actions before training.")
    before = evaluate(model, tokenizer, validation, tests, batch_size)
    vocab = tokenizer.get_vocab_size()
    pad = tokenizer.token_to_id("<pad>")
    schedule = ("prose", "workflow", "math", "python", "workflow", "gsm8k", "mbpp", "workflow", "python", "math")
    rng = random.Random(seed)
    cursors = {name: _batch_indices(len(records), batch_size, random.Random(rng.randrange(2**32)))
               for name, records in streams.items()}
    supervised = dict.fromkeys(streams, 0)
    recent = {name: [] for name in streams}
    model.train()
    start = time.monotonic()
    for step in range(1, steps + 1):
        task = schedule[(step - 1) % len(schedule)]
        indices = next(cursors[task])
        if task == "prose":
            batch = streams[task][indices].to(device)
            inputs, targets = batch[:, :-1], batch[:, 1:]
        else:
            inputs, targets = question_batch([streams[task][index] for index in indices], pad, device)
        supervised[task] += int((targets != pad).sum().item())
        optimizer.zero_grad(set_to_none=True)
        with _precision(device):
            logits, _, _, review, trace = _logits(model, inputs, vocab, valid=inputs != pad, targets=targets, pad=pad)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=pad)
        (loss + review).backward()
        del review, trace
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0, error_if_nonfinite=True)
        optimizer.step()
        recent[task].append(loss.item())
        if step in (1, 10) or step % 100 == 0 or step == steps:
            scores = ", ".join(f"{name} {sum(values) / len(values):.2f}" for name, values in recent.items() if values)
            _progress(f"Skills step {step}/{steps} | {scores} | {time.monotonic() - start:.1f}s")
            for values in recent.values():
                values.clear()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.monotonic() - start
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    _progress("Scoring the trained model on the same held-out examples and live tool tasks.")
    after = evaluate(model, tokenizer, validation, tests, batch_size)
    report = {
        "base_id": source["base_id"], "length": source["length"], "seed": seed,
        "starting_overlay": str(language.resolve()), "parameters": metadata["parameters"],
        "trainable_parameters": sum(saved[name].numel() for name in trainable),
        "steps": steps, "training_seconds": seconds, "learning_rate": learning_rate,
        "training_examples": {name: len(examples) for name, examples in streams.items()},
        "supervised_tokens_by_task": supervised, "before": before, "after": after,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".skill-training-") as directory:
        staging = Path(directory)
        save_file({name: parameter.detach().cpu() for name, parameter in saved.items()}, staging / "language.safetensors")
        copy_groups(language, staging)
        copyfile(language / "tokenizer.json", staging / "tokenizer.json")
        if (language / "writer.safetensors").is_file():
            copyfile(language / "writer.safetensors", staging / "writer.safetensors")
            report["writer_overlay"] = True
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(output)
    return {"directory": str(output.resolve()), "steps": steps, "training_seconds": seconds,
            "before": {key: {k: v for k, v in values.items() if k not in ("trials", "traces")}
                       for key, values in before.items()},
            "after": {key: {k: v for k, v in values.items() if k not in ("trials", "traces")}
                      for key, values in after.items()}}
