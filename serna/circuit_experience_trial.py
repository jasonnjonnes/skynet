"""Replicate the 72-world verifier test, then allow limited teacher visits."""
import argparse
from pathlib import Path
from time import monotonic

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from .circuit_baselines import predict
from .circuit_confidence import ConfidenceHead
from .circuit_experience import FieldTeacher, journey
from .circuit_panels import pack, panels
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import Subconscious, effect
from .subconscious_sleep import SEEDS, writer
from .verification_cases import load_verifier


REPEAT = ("immediate", "accumulate", "provisional")
FRESH = REPEAT + ("teacher", "random_teacher", "delayed", "shuffled", "delayed_teacher")
CALIBRATION = ("provisional", "calibrated", "teacher", "calibrated_teacher", "random_teacher")


def observations(panel, seed):
    clean = panel.y.flatten(0, 1)[:, :16]
    burst = clean.clone()
    gen = torch.Generator(device=clean.device).manual_seed(seed)
    flips = torch.rand(burst[:, 8:12].shape, generator=gen, device=clean.device) < .25
    burst[:, 8:12] *= 1 - 2*flips
    return dict(clean=clean, noisy=panel.noisy.flatten(0, 1)[:, :16],
                drift=panel.drift.flatten(0, 1), burst=burst)


def trained(root, mode, seed, device):
    net = Subconscious().to(device)
    net.load_state_dict(load_file(root/f"{mode}-{seed}.safetensors"))
    return net.eval().requires_grad_(False)


def trial(writer, judge, x, observed, q, mode, reference=None, random_choices=None, *,
          calibrator=None, grade_support=None):
    decisions = {}
    votes, errors, brier = [], [], []
    asked = fixed = 0
    for i in range(0, len(x), 192):
        s = slice(i, i+192)
        teacher = None if reference is None else FieldTeacher(reference[s])
        choices = None if random_choices is None else random_choices[s]
        snapshots, audit = journey(writer, judge, x[s], observed[s], mode, teacher=teacher,
                                   random_choices=choices, calibrator=calibrator)
        for stage, matrix in snapshots.items():
            decisions.setdefault(stage, []).append(pack(predict(matrix, q[s])).short().cpu())
        votes.append(audit["votes"])
        errors.append(audit["calibration"])
        if grade_support is not None:
            # Independent scoring only after the episode has finished. Includes
            # inaccurate reports that the teacher was never asked to recheck.
            answer, raw, forecast = audit["forecasts"]
            actual = answer.eq(effect(x[s], grade_support[s]) > 0).float()
            brier.append(torch.stack([(actual-p).square().mean() for p in (raw, forecast)]))
        asked += audit["queries"]
        fixed += audit["corrected_bits"]
    return ({k:torch.cat(rows) for k, rows in decisions.items()},
            dict(teacher_visits=asked, corrected_bits=fixed,
                 verified_brier_raw_monitor=torch.stack(brier).mean(0).tolist() if brier else None,
                 votes_accept=int(torch.cat(votes).sum()),
                 raw_brier_monitor_brier_bit_hit_confidence=torch.stack(errors).mean(0).tolist()))


def verify_replication(verified, results):
    # Only compare previously locked predictions after the full new run.
    matches = {}
    with safe_open(verified/"native-decisions.safetensors", framework="pt", device="cpu") as f:
        for name in ("clean", "noisy", "drift", "burst"):
            for seed in SEEDS:
                for arm, old in (("immediate", "gated"), ("accumulate", "original")):
                    key = f"{name}/{seed}/"
                    matches[key+arm] = int((results[key+arm+"/16"] != f.get_tensor(key+old)).sum())
    return matches


@torch.inference_mode()
def run(args):
    t = monotonic()
    args.store.mkdir(parents=True, exist_ok=True)
    repeat = args.offset == 3000
    calibrating = args.offset == 12000
    arms = REPEAT if repeat else CALIBRATION if calibrating else FRESH
    offset = args.offset
    burst_seed = 9034117 if repeat else 9034119 if calibrating else 9034118
    dump(args.store/f"plan-{offset}.json", dict(offset=offset, worlds=72, arms=arms, seeds=SEEDS,
         states=4096, buttons=24, observations=16, queries=128, burst_seed=burst_seed,
         teacher="repeat one of four after predictions, before update, same current rule",
         primary="whole-state accuracy after 16, equally weighted conditions and seeds"))
    judge = load_verifier(args.verifier, args.device)
    head = None
    if calibrating:
        head = ConfidenceHead().to(args.device)
        head.load_state_dict(load_file(args.store/"confidence.safetensors"))
        head.eval().requires_grad_(False)
    panel = panels(args.device, offset=offset, variable=True)
    x, q = panel.x.flatten(0, 1)[:, :16], panel.q.flatten(0, 1)
    evidence = observations(panel, burst_seed)
    lock, records = {}, {}
    for seed in SEEDS:
        original = writer(args.source, seed, 1000, args.device)
        writers = {a:original for a in arms}
        if not repeat and not calibrating:
            writers["delayed"] = trained(args.store, "delayed", seed, args.device)
            writers["delayed_teacher"] = writers["delayed"]
            writers["shuffled"] = trained(args.store, "shuffled", seed, args.device)
        gen = torch.Generator(device=args.device).manual_seed(12903 + seed)
        random_choice = torch.randint(4, (len(x), 4), generator=gen, device=args.device)
        for name, seen in evidence.items():
            for arm in arms:
                key = f"{name}/{seed}/{arm}"
                # On a moving rule repeat the actual measurement at its original
                # time. A teacher cannot supply answers from the future rule.
                verified = seen if name == "drift" else evidence["clean"]
                reference = verified if arm.endswith("teacher") else None
                mode = arm if arm in REPEAT else "provisional"
                predictions, audit = trial(
                    writers[arm], judge, x, seen, q, mode, reference,
                    random_choice if arm == "random_teacher" else None,
                    calibrator=head if arm.startswith("calibrated") else None,
                    grade_support=verified if calibrating else None)
                records[key] = audit
                lock.update({key+"/"+stage:values for stage, values in predictions.items()})
            print(seed, name, "locked", round(monotonic()-t, 1), "s", flush=True)
    save_new(args.store, f"worlds-{offset}", lock)
    dump(args.store/f"monitor-{offset}.json", records)
    if repeat:
        mismatches = verify_replication(args.verifier, lock)
        dump(args.store/"replication.json", mismatches)
        print("Historical prediction differences", sum(mismatches.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source", "verifier", "store"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--offset", type=int, choices=(3000, 9000, 12000), required=True)
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(3)
    run(parser.parse_args())
