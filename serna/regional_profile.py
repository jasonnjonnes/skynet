"""Measure a disposable training run on identical story batches using CUDA events."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from . import custom, grouped, language
from .compare_stories import story_batches
from .custom_io import load_checkpoint
from .learning import LanguageUpdate


class Timings:
    """Inclusive device times. Events in nested calls overlap by design."""
    def __init__(self):
        self.events = defaultdict(list)
        self.counts = []

    def wrap(self, stack, module, method, name, static=False):
        fn = getattr(module, method)

        @wraps(fn)
        def measured(*args, **kwargs):
            if name == "grouped_signal":
                activity = args[2].detach().flatten(0, 1).flatten(1)
                self.counts.append((activity > 0).sum(0))
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            result = fn(*args, **kwargs)
            b.record()
            self.events[name].append((a, b))
            return result

        stack.enter_context(patch.object(module, method, staticmethod(measured) if static else measured))

    def install(self, stack, learner):
        self.wrap(stack, language, "_logits", "forward")
        self.wrap(stack, torch.Tensor, "backward", "backward")
        self.wrap(stack, custom, "recurrent_scan", "recurrence")
        self.wrap(stack, custom.RegionalBlock, "forward", "blocks")
        self.wrap(stack, custom.RegionalBlock, "recruit", "recruit")
        self.wrap(stack, grouped, "grouped_signal", "grouped_signal")
        kernel = learner.model.blocks[0].parallel_glu or grouped._GroupedGLU
        self.wrap(stack, kernel, "forward", "wide_forward", True)
        self.wrap(stack, kernel, "backward", "wide_backward", True)
        self.wrap(stack, custom.ReasoningLoop, "forward", "reasoning")
        self.wrap(stack, language, "reasoning_loss", "reasoning_loss")
        self.wrap(stack, learner.budget, "commit", "group_commit")
        self.wrap(stack, learner.optimizer, "step", "adam")
        self.wrap(stack, torch.nn.utils, "clip_grad_norm_", "clip")

    def report(self, steps):
        counts = torch.stack(self.counts).cpu()
        padded = counts.max(1).values * counts.size(1)
        useful = counts.sum(1)
        executed = [int(n) if grouped.use_compact(c.tolist(), int(c.max())) else int(p)
                    for c, p, n in zip(counts, padded, useful)]
        return dict(executed_rows=sum(executed), inclusive_ms={k: sum(a.elapsed_time(b) for a, b in times)/steps
                                  for k, times in self.events.items()},
                    active_rows_per_group=float(counts.float().mean()),
                    mean_busiest_group=float(counts.max(1).values.float().mean()),
                    total_rows=int(counts.sum()),
                    padded_rows=int(counts.max(1).values.sum()) * counts.size(1),
                    percentiles=torch.quantile(counts.float(), torch.arange(11)/10).tolist())


def profile(steps, output, padded=False, microbatch=4, *, fused_scan=False, fused_adam=False, full_embedding=False):
    torch.set_num_threads(3)
    torch.manual_seed(7)
    root = Path(".serna")
    device = torch.device("cuda")
    tok, held, batches = story_batches(root, 600)
    digest = hashlib.sha256(held.numpy().tobytes())
    for b in batches:
        digest.update(b.numpy().tobytes())
    print("Loading regional base", flush=True)
    model, _ = load_checkpoint(root / "serena-regional", device)
    model.train()
    learner = LanguageUpdate(model, 0.00035, groups=4, interval=8, sleep_every=0, token_limit=64 * microbatch,
                             vocabulary=None if full_embedding else tok.get_vocab_size(),
                             fused_scan=fused_scan and not padded, fused_adam=fused_adam)
    if padded:
        for block in model.blocks:
            block.parallel_glu = None
    parallel = model.blocks[0].parallel_glu is not None
    print("parallel", parallel, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.89, torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats()
    pad, vocab = tok.token_to_id("<pad>"), tok.get_vocab_size()
    times, losses, targets = [], [], []
    timing = Timings()
    report = dict(parallel=parallel, force_padding=padded, gpu=torch.cuda.get_device_name(), torch=torch.__version__, seed=7, batch=8,
                  length=64, microbatch=microbatch, data_sha256=digest.hexdigest(), profile_steps=[6, 7, 8, 9])

    def update(b):
        x, y = b[:, :-1].to(device), b[:, 1:].to(device)
        return learner.update(x, y, vocab, pad)

    for i, batch in enumerate(batches[:steps], 1):
        targets.append(int(batch[:, 1:].ne(pad).sum()))
        with ExitStack() as hooks:
            if i in report["profile_steps"]:
                timing.install(hooks, learner)
            torch.cuda.synchronize()
            start = time.perf_counter()
            losses.append(update(batch))
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
        if i == 1:
            torch.cuda.empty_cache()
        if i == 9:
            timing_summary = timing.report(4)
            if parallel:
                timing_summary.pop("executed_rows")
                timing_summary["tile_rows"] = int(((torch.stack(timing.counts) + 63) // 64).sum()) * 64
            report.update(timing_summary)
            print(timing_summary, flush=True)
        if i == 20 and steps > 20:
            model.eval()
            report["validation_at_20"] = language._score(model, held, tok, 4)
            model.train()
        if i in (1, 5, 9, 20, 50, 75, steps):
            report.update(steps=i, seconds=sum(times), targets=sum(targets), tps=sum(targets)/sum(times),
                          peak_mib=torch.cuda.max_memory_allocated()/2**20, losses=losses, times=times)
            print(i, report["tps"], "tokens/s", report["peak_mib"], "MiB", flush=True)
            output.write_text(json.dumps(report, indent=2))
    model.eval()
    report["validation"] = language._score(model, held, tok, 4)
    report["learning"] = learner.report()
    report["steady_tps"] = sum(targets[9:])/sum(times[9:])
    output.write_text(json.dumps(report, indent=2))
    print(report["validation"], report["steady_tps"], "unprofiled tokens/s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--padded", action="store_true", help="force the original full padding policy")
    parser.add_argument("--microbatch", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--fused-scan", action="store_true", help="use the experimental CUDA recurrent scan")
    parser.add_argument("--fused-adam", action="store_true", help="use fused AdamW for the shared weights")
    parser.add_argument("--full-embedding", action="store_true", help="include unused token rows in AdamW")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 10 <= args.steps <= 600 or args.output.exists():
        parser.error("Provide a new output file and 10 to 600 steps")
    with ExitStack() as settings:
        if args.padded:
            settings.enter_context(patch.object(grouped, "use_compact", lambda counts, capacity: False))
        profile(args.steps, args.output, args.padded, args.microbatch, fused_scan=args.fused_scan,
                fused_adam=args.fused_adam, full_embedding=args.full_embedding)
