"""Matched speed and learning curves on Serena's first story corpus."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from .custom_io import load_checkpoint
from .language import (_base_id, _batch_indices, _logits, _precision, _score, _stories, _trainable, _windows,
                       PROMPTS, _samples, _transition)


def story_batches(root, steps):
    tokenizer = Tokenizer.from_file(str(root / "language-001/tokenizer.json"))
    stories = _stories(root / "language-data/train.txt")
    seen = set(stories)
    held = [s for s in _stories(root / "language-data/validation.txt") if s not in seen]
    train = _windows(stories, tokenizer, 64)
    test = _windows(held, tokenizer, 64)
    rng = random.Random(7)
    test = test[rng.sample(range(len(test)), 128)]
    batches = _batch_indices(len(train), 8, rng)
    return tokenizer, test, [train[next(batches)] for _ in range(steps)]


def story_trial(root, name, steps, microbatch, output):
    torch.set_num_threads(3)
    torch.manual_seed(7)
    device = torch.device("cuda")
    tokenizer, test, batches = story_batches(root, steps)
    pad = tokenizer.token_to_id("<pad>")
    digest = hashlib.sha256(test.numpy().tobytes())
    for batch in batches:
        digest.update(batch.numpy().tobytes())
    base = {"legacy": "custom-serena-2.7b", "regional": "serena-regional"}[name]
    print("Loading", base, flush=True)
    model, info = load_checkpoint(root / base, device)
    assert info["training_steps"] == 0
    params = []
    for key, param in model.named_parameters():
        param.requires_grad_(_trainable(key) and not _transition(key))
        if param.requires_grad:
            param.data = param.data.float()
            params.append(param)
    optimizer = torch.optim.AdamW(params, lr=0.00035, foreach=False)
    report = dict(model=name, parameters=info["parameters"], trainable=sum(p.numel() for p in params),
                  seed=7, batch=8, microbatch=microbatch, length=64, learning_rate=0.00035,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, data_sha256=digest.hexdigest(),
                  vocabulary=tokenizer.get_vocab_size(), curve=[])
    times = []
    counts = []
    torch.cuda.reset_peak_memory_stats()

    def measure():
        model.eval()
        scores = _score(model, test, tokenizer, 8)
        point = dict(step=len(times), seconds=sum(times), targets=sum(counts), **scores)
        if len(times) > 5:
            point["targets_per_second_after_warmup"] = sum(counts[5:]) / sum(times[5:])
            point["ms_per_step_after_warmup"] = 1000 * sum(times[5:]) / (len(times) - 5)
        report["curve"].append(point)
        report["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        print(point, "peak MiB", round(report["peak_mib"]), flush=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        model.train()

    measure()
    for index, batch in enumerate(batches, 1):
        n = int((batch[:, 1:] != pad).sum())
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for part in batch.split(microbatch):
            x, y = part[:, :-1].to(device), part[:, 1:].to(device)
            with _precision(device):
                logits, homeostasis, _, review, trace = _logits(
                    model, x, report["vocabulary"], valid=x != pad, targets=y, pad=pad)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=pad, reduction="sum") / n
                loss = loss + 0.02 * homeostasis * (len(part) / len(batch))
                loss = loss + review * ((y != pad).sum() / n)
            loss.backward()
            del review, trace
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        counts.append(n)
        if index in (20, 100, 300, steps):
            measure()
        elif index == 1 or index % 50 == 0:
            print("Update", index, "seconds", round(sum(times), 2), flush=True)
    if steps == 600:
        from shutil import copyfile
        from safetensors.torch import save_file

        folder = output.with_suffix("")
        folder.mkdir()
        model.eval()
        report.update(base_id=_base_id(root / base), steps=steps, training_seconds=sum(times),
                      training_tokens=sum(counts), before=report["curve"][0], after=report["curve"][-1],
                      after_samples=_samples(model, tokenizer, PROMPTS, new_tokens=24, length=64, seed=7))
        save_file({key: p.detach().cpu() for key, p in model.named_parameters() if _trainable(key)},
                  folder / "language.safetensors")
        copyfile(root / "language-001/tokenizer.json", folder / "tokenizer.json")
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("legacy", "regional"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--microbatch", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix("").exists() or args.steps <= 0:
        parser.error("Choose a fresh output path and a positive step count.")
    story_trial(Path(".serna"), args.model, args.steps, args.microbatch, args.output)
