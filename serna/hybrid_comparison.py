"""Paired CPU writer experiment on new synthetic laws.

All arms see identical public features and ordered observations. Only grade()
sees exam answers. Each exam transplants one writer into zero local matrices.
Primary comparison: fresh original and fresh hybrid, with matching practice.
Two context arms start with historical training and report separately. The
archived mixture contains the old writer. Fixed rules and SGD have no learned
writer. The regional model, task library and language system are absent.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .archived_writer import ArchivedWriter
from .circuit_panels import unpack
from .hybrid_writer import HybridWriter
from .subconscious import Subconscious, features, forecast


FAMILIES = ("switch", "parity", "conjunction", "selector")
BUDGETS = (4, 8, 12, 16)
MODES = ("original", "hybrid", "pretrained", "archived")
LABELS = {
    "original": "Original writer initialized from scratch",
    "hybrid": "Independent hybrid writer initialized from scratch",
    "pretrained": "Original writer with historical training",
    "archived": "Previous mixture containing the pretrained original writer",
    "fixed": "Fixed local rule without learned modulation",
    "sgd": "Online gradient descent on the local matrix",
}


@dataclass(frozen=True)
class Lesson:
    cues: torch.Tensor
    observations: torch.Tensor
    replacement: torch.Tensor
    corrections: torch.Tensor
    queries: torch.Tensor


@dataclass(frozen=True)
class Grade:
    first: torch.Tensor
    second: torch.Tensor
    active: torch.Tensor


def panel(seed, n, *, exam):
    """Generate n independent worlds of each family. No selector in sleep.

    Study, later replacement readings and query inputs are disjoint in each
    world. A fixed permutation separates every sleep input from every exam
    input. B reverses one of A's three active outputs, preserving two.
    """
    if type(n) is not int or n < 1:
        raise ValueError("Need a positive number of worlds per family")
    families = len(FAMILIES) if exam else len(FAMILIES)-1
    count = n*families
    rng = torch.Generator().manual_seed(seed)
    pool = torch.randperm(4096, generator=torch.Generator().manual_seed(325979)).chunk(2)[int(exam)]
    ids = torch.rand(count, len(pool), generator=rng).argsort(-1)[:, :56]
    x = unpack(pool[ids])
    order = torch.rand(count, 12, generator=rng).argsort(-1)
    source, active = order.split((9, 3), dim=1)
    signs = torch.randint(2, (count, 1, 9), generator=rng).float()*2-1
    u,v,s = (x.gather(-1, source[:, None].expand(-1, 56, -1))*signs).chunk(3, -1)
    kinds = (u, u*v, ((u > 0) & (v > 0)).float()*2-1, torch.where(s > 0, u, v))
    changes = torch.cat([k[i*n:(i+1)*n] for i,k in enumerate(kinds[:families])])
    index = active[:, None].expand(-1, 56, -1)
    # Targets are signed change indicators. An inactive output always persists.
    a = -torch.ones_like(x)
    a.scatter_(-1, index, changes)
    b = a.clone()
    b.scatter_(-1, index[:, :, :1], -changes[:, :, :1])
    first, second, probes = features(x).split((16, 8, 32), 1)
    return (Lesson(first, a[:, :16].clone(), second, b[:, 16:24].clone(), probes),
            Grade(a[:, 24:].clone(), b[:, 24:].clone(), active))


def _write(writer, memory, cue, outcome, commit):
    # The modulator is a generic signed calibration residual. It is computed
    # from this reading only, against the original, pre-write forecast.
    if hasattr(writer, "feedback"):
        with torch.no_grad():
            logits = forecast(memory.fast, cue)
            correct = ((logits > 0) == (outcome > 0)).float()
            error = correct - logits.abs().sigmoid()
    updated, decision = writer(memory, cue, outcome)
    if hasattr(writer, "feedback"):
        updated = writer.feedback(updated, error, trace=memory.trace)
    return writer.consolidate(updated, decision) if commit else updated


def _sgd(weights, cue, outcome, rate):
    """One conventional supervised gradient step on each observed state."""
    with torch.enable_grad():
        w = weights.detach().requires_grad_()
        loss = F.softplus(-forecast(w, cue)*outcome).sum()
        grad, = torch.autograd.grad(loss, w)
    return (w - rate*grad).detach()


@torch.no_grad()
def predict(lesson, *, writer=None, rate=None):
    """Queries are read-only. grade() alone receives the hidden answers."""
    if (writer is None) == (rate is None):
        raise ValueError("Select SGD or a writer")
    batch, _, width = lesson.cues.shape
    size = (batch, lesson.observations.size(-1), width)

    def empty():
        return writer.empty(*size) if writer is not None else torch.zeros(size)

    def study(state, x, y, record=None):
        for t,(a,b) in enumerate(zip(x.unbind(1), y.unbind(1), strict=True),1):
            state = (_write(writer, state, a, b, t%4 == 0) if writer is not None
                     else _sgd(state, a, b, rate))
            if record is not None and t in BUDGETS:
                record.append(read(state))
        return state

    def read(state):
        return forecast(state.fast if writer is not None else state, lesson.queries)

    curve = []
    state = study(empty(), lesson.cues, lesson.observations, curve)
    # Only the committed weights cross this session boundary.
    durable = state.reset_to_slow() if writer is not None else state.clone()
    recalled = read(durable)
    revised = read(study(durable, lesson.replacement, lesson.corrections))
    control = read(study(empty(), lesson.replacement, lesson.corrections))
    predictions = (torch.stack(curve, 1), recalled, revised, control)
    if not all(p.isfinite().all() for p in predictions):
        raise FloatingPointError("Nonfinite writer prediction")
    return predictions


def grade(predictions, target):
    curve, recalled, revised, control = predictions
    truth = target.first > 0
    exact = ((curve > 0) == truth[:, None]).all(-1).double().mean(-1)
    columns = target.active[:, None].expand(-1, truth.shape[1], -1)

    def active(logits, values):
        return ((logits > 0) == (values > 0)).gather(-1, columns)

    before = active(recalled, target.first)
    after = active(revised, target.second)
    baseline = active(control, target.second)
    def mean(x):
        return x.flatten(1).double().mean(1)
    rows = {f"exact_{n}": exact[:, i] for i,n in enumerate(BUDGETS)}
    previous = mean(before[:, :, 1:])
    retained = mean(after[:, :, 1:])
    adjusted, fresh = mean(after[:, :, :1]), mean(baseline[:, :, :1])
    rows.update(mean_exact=exact.mean(1),
                unchanged_exact=mean((~truth).all(-1)),
                active_16=mean(active(curve[:, -1], target.first)),
                slow_exact=mean(((recalled > 0) == truth).all(-1)),
                retained_before=previous, retained_after=retained, net_retention=retained-previous,
                lost=mean(before[:, :, 1:] & ~after[:, :, 1:]),
                gained=mean(~before[:, :, 1:] & after[:, :, 1:]),
                revised=adjusted, from_scratch=fresh, transfer=adjusted-fresh,
                revised_exact=mean(((revised > 0) == (target.second > 0)).all(-1)))
    return rows


def _practice_loss(writer, lesson, target):
    state = writer.empty(len(lesson.cues), 12, lesson.cues.size(-1))
    losses = []
    def score(w, correct):
        return F.softplus(-forecast(w, lesson.queries)*correct).mean()
    for t,(a,b) in enumerate(zip(lesson.cues.unbind(1), lesson.observations.unbind(1), strict=True),1):
        state = _write(writer, state, a, b, t%4 == 0)
        if t in BUDGETS:
            losses.append(.65*score(state.fast, target.first)+.35*score(state.slow, target.first))
    # Retain two old rules while adapting the other. Only slow matrices cross.
    state = state.reset_to_slow()
    for t,(a,b) in enumerate(zip(lesson.replacement.unbind(1), lesson.corrections.unbind(1), strict=True),1):
        state = _write(writer, state, a, b, t%4 == 0)
    losses.append(score(state.fast, target.second))
    return torch.stack(losses).mean()


def sleep(writer, practice, lr):
    writer.train().requires_grad_(True)
    opt = torch.optim.AdamW(writer.parameters(), lr=lr, weight_decay=0.)
    start = perf_counter()
    history = []
    for lesson,target in practice:
        opt.zero_grad(set_to_none=True)
        loss = _practice_loss(writer, lesson, target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(writer.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append(dict(loss=float(loss.detach()), grad_norm=float(norm)))
    writer.eval().requires_grad_(False)
    return dict(seconds=perf_counter()-start, steps=history)


def load_writer(root, factory=Subconscious):
    """Read only the writer tensors after checking the base shard digest."""
    from .base import _digest, _identity, _read
    manifest = _read(root / "base.json")
    files = manifest["files"]
    space = _identity(files, manifest["config"])
    if (space != manifest["space"] or
            _identity(manifest["state"], space) != manifest["identity"]):
        raise ValueError("Mismatched base identity")
    name = "model.safetensors.index.json"
    if _digest(root / name) != files[name]:
        raise ValueError("Invalid index")
    index = _read(root / name)["weight_map"]
    keys = {k:v for k,v in index.items() if k.startswith("native_writer.")}
    weights = {}
    for name in sorted(set(keys.values())):
        if Path(name).name != name or _digest(root / name) != files[name]:
            raise ValueError("Invalid native writer shard")
        with safe_open(root / name, framework="pt", device="cpu") as shard:
            for key, value in keys.items():
                if value == name:
                    weights[key.removeprefix("native_writer.")] = shard.get_tensor(key)
    model = factory()
    if model.state_dict().keys() != weights.keys():
        raise ValueError(f"Comparison needs --base pointing to a {factory.__name__} generation")
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False), manifest["identity"]


def _save(writer, path):
    save_file({k: v.detach().cpu().clone().contiguous() for k,v in writer.state_dict().items()}, path)
    return sha256(path.read_bytes()).hexdigest()


def _reopen(path, mode):
    if mode in ("original", "pretrained"):
        fresh = Subconscious()
    elif mode == "archived":
        fresh = ArchivedWriter(mode="hybrid")
    elif mode in ("hybrid", "fixed"):
        fresh = HybridWriter()
        fresh.mode = mode
    else:
        raise ValueError(f"Unknown writer arm {mode}")
    fresh.load_state_dict(load_file(path), strict=True)
    return fresh.eval().requires_grad_(False)


def _starts(source, seed):
    # Initialize independently so the entire new writer matches the base
    # constructor exactly, no matter where the parent tensors came from.
    def initialize(factory):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return factory()
    return dict(
        original=initialize(Subconscious),
        hybrid=initialize(HybridWriter),
        pretrained=source,
        archived=initialize(lambda: ArchivedWriter.from_writer(source, mode="hybrid")),
    )


def _evaluate(exams, **params):
    start = perf_counter()
    records = [grade(predict(lesson, **params), key) for lesson,key in exams]
    seconds = perf_counter() - start
    scores = {k:torch.stack([r[k].view(len(FAMILIES), -1) for r in records]) for k in records[0]}
    summary = {k:float(x.mean()) for k,x in scores.items()}
    by_family = {f:{k:float(x[:, i].mean()) for k,x in scores.items()} for i,f in enumerate(FAMILIES)}
    return dict(seconds=seconds, average=summary, by_family=by_family,
                seed_means=scores["mean_exact"].mean((1,2)).tolist())


def _paired(first, second):
    deltas = torch.tensor(second["seed_means"], dtype=torch.double) - torch.tensor(
        first["seed_means"], dtype=torch.double)
    return dict(mean=float(deltas.mean()), per_seed=deltas.tolist(),
                positive_seeds=int((deltas > 0).sum()))


def compare(base, output, *, steps=20, batch=3, n=6, seeds=6, seed=908317, lr=.0007,
            controller_seed=731):
    """Fit on a fixed schedule and save before generating any test environment."""
    if (any(type(v) is not int or v < 1 for v in (steps,batch,n,seeds))
            or type(controller_seed) is not int or not 0 < lr <= 1):
        raise ValueError("Invalid study budget")
    source, parent = load_writer(base)
    initial = _starts(source, controller_seed)
    output.mkdir(exist_ok=False, parents=True)
    starts = {mode:("initial" if mode == "hybrid" else mode+"_initial") for mode in MODES}
    hashes = {stem:_save(initial[mode], output/(stem+".safetensors")) for mode,stem in starts.items()}
    sizes = {mode:sum(p.numel() for p in model.parameters()) for mode,model in initial.items()}
    # Distinct seed ranges plus disjoint state pools. No exam-based stopping.
    practice = [panel(seed+2*i, batch, exam=False) for i in range(steps)]
    rates = (.0001, .001, .01, .05, .1, .5)
    start = perf_counter()
    tuning = {rate:sum(float(grade(predict(lesson,rate=rate), key)["mean_exact"].mean())
                           for lesson,key in practice)/steps for rate in rates}
    rate = max(tuning, key=tuning.get)
    tuning_seconds = perf_counter()-start
    training = {}
    for mode in MODES:
        model = _reopen(output/(starts[mode]+".safetensors"), mode)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            training[mode] = sleep(model, practice, lr)
        hashes[mode] = _save(model, output/(mode+".safetensors"))
        print("Saved", mode, round(training[mode]["seconds"],2), "s", flush=True)
    keys = [seed + 2*i+1 for i in range(seeds)]
    plan = dict(writer_architecture="serena-hybrid-2", parent=parent, sha256=hashes,
                seed=seed, controller_seed=controller_seed, labels=LABELS, writer_parameters=sizes,
                primary=["original", "hybrid"], pretrained_context=["pretrained", "archived"],
                steps=steps, worlds_per_step=3*batch,
                lr=lr, sgd_rate=rate, sgd_tuning=tuning, exam_seeds=keys, worlds_per_family=n,
                budgets=BUDGETS, total_exam_worlds=len(keys)*n*4, queries_per_world=32,
                threads=torch.get_num_threads())
    (output/"plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    exams = [panel(k, n, exam=True) for k in keys]
    results = {"sgd":_evaluate(exams, rate=rate),
               "fixed":_evaluate(exams,writer=_reopen(output/"initial.safetensors","fixed"))}
    for mode in MODES:
        before = _reopen(output/(starts[mode]+".safetensors"), mode)
        results[mode+"_before"] = _evaluate(exams, writer=before)
        results[mode] = _evaluate(exams, writer=_reopen(output/(mode+".safetensors"),mode))
    gains = {mode:_paired(results[mode+"_before"], results[mode]) for mode in MODES}
    contrasts = {mode:_paired(results[mode], results["hybrid"])
                 for mode in ("original","sgd","fixed","pretrained","archived")}
    report = dict(plan=plan, training=training, arms=results, transplantation=gains,
                  hybrid_minus=contrasts, sgd_tuning_seconds=tuning_seconds,
                  scope="Isolated CPU matrices, equal observations, unequal runtime. "
                  "Original and hybrid train from scratch on identical practice batches. "
                  "Pretrained and archived retain the original learned writer as context. "
                  "No task library or regional core. Selector held out of this sleep only.")
    (output/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    for mode,row in results.items():
        arm = mode.removesuffix("_before")
        stage = ("before sleep" if mode != arm else "after sleep") if arm in MODES else "control"
        print(LABELS[arm], stage, {k:round(v,4) for k,v in row["average"].items() if k in
                     ("mean_exact","exact_16","slow_exact","retained_after","revised")}, flush=True)
    return report


def main():
    from .base import default_path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, help="Original integrated generation before either hybrid writer")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--batch", type=int, default=3, help="worlds per practice family per step")
    cli.add_argument("--n", type=int, default=6, help="exam worlds per family per seed")
    cli.add_argument("--seeds", type=int, default=6)
    cli.add_argument("--seed", type=int, default=908317)
    cli.add_argument("--controller-seed", type=int, default=731,
                     help="Seed for the independent initialization of each writer")
    args = vars(cli.parse_args())
    torch.set_num_threads(2)
    if args["base"] is None:
        args["base"] = default_path()
    compare(**args)


if __name__ == "__main__":
    main()
