"""Ten matched sleep cycles. Save experimental weights before opening an exam."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from .core_consolidation import ALLOWED_REGIONS
from .language import _logits, _precision, _stories, _windows
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious_sleep import SEEDS, writer
from .teacher_exam import load
from .wide_ledger import PatchLedger
from .wide_plasticity import eligible_count
from .wide_world_core import CircuitEncoder, sleep_step


@torch.no_grad()
def language_guard(model, tok, windows):
    device = model.tokens.weight.device
    scores = []
    for sample in windows.split(8):
        with _precision(device):
            scores.append(_logits(model, sample[:, :-1], tok.get_vocab_size()).float())
    logits = torch.cat(scores)
    labels = windows[:, 1:].masked_fill(windows[:, 1:] == tok.token_to_id("<pad>"), -100)
    correct = logits.argmax(-1).eq(labels)
    nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    if not torch.isfinite(nll):
        raise FloatingPointError("Nonfinite language guard")
    return correct, dict(tokens=int((labels != -100).sum()), correct=int(correct.sum()), nll=float(nll))


def save_writer(root, tag, net):
    save_new(root, tag, {k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()})


def train(args):
    if args.cycles < 1 or args.paths < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Invalid experiment dimensions")
    start = monotonic()
    root = args.store
    root.mkdir(parents=True, exist_ok=False)
    plan = dict(cycles=args.cycles, seeds=args.seeds, paths=args.paths, worlds=24, offset=15000,
                budgets=[4,8,12,16,24,32], conditions=["clean","noisy","drift","burst"],
                arms=["restricted","wide","lookup","nearest","local"],
                stage="fresh writer memory in each exam", noise_seed=1587221,
                primary="paired accuracy averaged over budgets, conditions and seeds",
                acquisition="first sampled 75 percent per world and seed with reach fraction",
                prior_skill_checks="retention at 32 and first 32 validation language windows",
                practices_per_cycle=4, practice_batch=16, key=125000000,
                checkpoint=str(args.checkpoint), source=str(args.source))
    dump(root/"plan.json", plan)
    model, tok = load(args)
    system = model.verified_learner(tok.get_vocab_size())
    device = model.tokens.weight.device
    windows = _windows(_stories(args.language)[:64], tok, 32)[:32].to(device)
    initial, baseline = language_guard(model, tok, windows)
    encoder = CircuitEncoder(system)
    save_new(root, "baseline", dict(cues=encoder.base.cues.cpu(), readout=encoder.readout.cpu()))
    eligible = eligible_count(model, ALLOWED_REGIONS)
    dump(root/"baseline.json", dict(eligible=eligible, language=baseline, fidelity=encoder.fidelity))
    print("Initial", eligible, baseline, encoder.fidelity, "elapsed", round(monotonic()-start,1), flush=True)
    from .wide_curiosity import native_probe
    dump(root/"native-0.json", native_probe(model, encoder.inputs))
    for seed in args.seeds:
        net = writer(args.source, seed, 1000, device)
        save_writer(root, f"writer-{seed}-0", net)
        arms = {a:deepcopy(net).train().requires_grad_(True) for a in ("restricted", "wide")}
        opts = {a:torch.optim.AdamW(m.parameters(), lr=.0007, weight_decay=.001)
                for a,m in arms.items()}
        current = encoder.base
        ledger = PatchLedger()
        try:
            for cycle in range(1, args.cycles+1):
                report = {}
                for arm, network in arms.items():
                    cues = encoder.base.cues if arm == "restricted" else current.cues
                    credit = torch.zeros_like(cues)
                    record = []
                    for kind in range(4):
                        key = plan["key"] + seed * 10000 + 4*cycle + kind
                        grad, loss, positive = sleep_step(network, opts[arm], cues, key, kind)
                        credit.add_(grad)
                        record.append(dict(key=key, loss=loss, positive=positive))
                    report[arm] = record
                    save_writer(root, f"writer-{seed}-{cycle}-{arm}", network)
                # Both writers got identical generated tasks. Only the wide copy
                # can modify the core. These edits persist into every next cycle.
                patch = encoder.propose(arms["wide"], current, credit, paths=args.paths)
                if not patch.size or len(patch.layers) != len(model.blocks):
                    raise RuntimeError("Missing core writes in a layer")
                patch.save(root/f"patch-{seed}-{cycle}.safetensors")
                patch.apply(model)
                ledger.add(patch)
                ledger.verify(model)
                updated = encoder.refresh()
                change = (updated.cues-current.cues).abs()
                if not change.count_nonzero():
                    raise RuntimeError("Expanded edit had no effect on the encoder")
                current = updated
                save_new(root, f"cues-{seed}-{cycle}", dict(cues=current.cues.cpu()))
                correct, language = language_guard(model, tok, windows)
                language.update(lost=int((initial & ~correct).sum()), gained=int((correct & ~initial).sum()))
                report.update(patch_size=patch.size, cumulative=ledger.report(), language=language,
                              changed_encodings=int(change.any(-1).sum()), cue_rms=float(change.square().mean().sqrt()))
                dump(root/f"update-{seed}-{cycle}.json", report)
                print(seed, cycle, "net", report["cumulative"]["net_weights"], "rms", report["cue_rms"],
                      "lost", language["lost"], "elapsed", round(monotonic()-start,1), flush=True)
            dump(root/f"native-{seed}.json", native_probe(model, encoder.inputs))
        finally:
            ledger.restore(model)
        if not torch.equal(encoder.refresh().cues, encoder.base.cues):
            raise RuntimeError("Could not reproduce the unpatched encoder")
        dump(root/f"restored-{seed}.json", dict(exact=True, **ledger.report()))
        print("Restored", seed, flush=True)
    dump(root/"complete.json", dict(elapsed=monotonic()-start,
                                    peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source", "store"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--language", type=Path, default=Path(".serna/language-data/validation.txt"))
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--paths", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    torch.set_num_threads(3)
    train(parser.parse_args())
