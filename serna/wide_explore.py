"""Does selecting observations help on independent, clean circuit worlds?"""
import argparse
from itertools import combinations
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from .circuit_experience import ResponseMonitor
from .circuit_panels import pack, panels
from .circuit_score import bootstrap, summarize
from .circuit_sleep import _advance
from .circuit_world import BITS, FAMILIES
from .learning_curve import save_new
from .retention_probe import dump
from .subconscious import Synapses, effect, forecast


OFFSET = 21000
RANDOM_SEED = 621391
ARMS = ("initial", "restricted", "wide")
POLICIES = ("random", "uncertainty", "critic")


def _critic_scores(writer, state, options, scores):
    """Marginalize the learned critic over both possible outcomes of each bit.

    The critic processes each output independently. Its two evaluations at
    all minus and all plus therefore cover both alternatives for every bit.
    Candidate synapses are discarded and no real outcomes enter this call.
    """
    prior = Synapses(*(x.repeat_interleave(4, dim=0) for x in state.tensors()))
    hypothetical = torch.ones_like(scores[:, 0].flatten(0, 1))
    expected = []
    for cues, logits in zip(options.unbind(1), scores.unbind(1), strict=True):
        flat = cues.flatten(0, 1)
        low = writer.observe(prior, flat, -hypothetical)[1].expected_gain
        high = writer.observe(prior, flat, hypothetical)[1].expected_gain
        gain = torch.lerp(low, high, logits.flatten(0, 1).sigmoid())
        expected.append(gain.mean(1).reshape(len(cues), 4))
    return torch.stack(expected, dim=1)


@torch.no_grad()
def choose(writer, state, candidates, random_choices):
    """Select one action in each set without seeing any of their outcomes."""
    if (candidates.shape != (len(state.fast), 4, 4, state.fast.size(-1))
            or random_choices.shape != candidates.shape[:2] or random_choices.dtype != torch.long
            or not ((random_choices >= 0) & (random_choices < 4)).all()):
        raise ValueError("Need four sets of four new cues and valid random choices")
    scores = forecast(state.fast, candidates.flatten(1, 2)).unflatten(1, (4, 4))
    gains = _critic_scores(writer, state, candidates, scores)
    if not (scores.isfinite().all() and gains.isfinite().all()):
        raise FloatingPointError("Invalid exploration scores")
    return dict(random=random_choices, uncertainty=scores.abs().mean(-1).argmin(-1),
                critic=gains.argmax(-1))


@torch.no_grad()
def predict(writer, table, x, observed, q, random_choices):
    """One independent context per button. All three policies start identically."""
    if (writer.training or x.shape != observed.shape or x.ndim != 3
            or x.size(1) < 20 or x.size(-1) != BITS or q.ndim != 3
            or len(x) != len(q) or q.size(-1) != BITS or len(table) != 1 << BITS):
        raise ValueError("Need frozen writer, circuit cues and at least 20 interventions")
    monitor = ResponseMonitor()
    state = writer.empty(len(x), BITS, table.size(-1))
    start = x[:, :4]
    a, b = table[pack(start)], effect(start, observed[:, :4])
    state, _ = _advance(writer, state, a, b, monitor.rate(state, a, b))
    options = table[pack(x[:, 4:20])].unflatten(1, (4, 4))
    choices = choose(writer, state, options, random_choices)
    # Only selected outcomes are exposed. Never update one policy's monitor
    # with another policy's observations.
    rows = torch.arange(len(x), device=x.device)[:, None]
    base = torch.arange(4, 20, 4, device=x.device)
    query = table[pack(q)]
    result = {}
    for name, index in choices.items():
        selected = base + index
        states = x[rows, selected]
        a = table[pack(states)]
        b = effect(states, observed[rows, selected])
        branch = ResponseMonitor()
        branch.hits = monitor.hits.clone()
        branch.counts = monitor.counts.clone()
        final, _ = _advance(writer, state, a, b, branch.rate(state, a, b))
        prediction = forecast(final.fast, query)
        if not prediction.isfinite().all():
            raise FloatingPointError("Invalid circuit prediction")
        result[name+"/choices"] = index.byte().cpu()
        result[name+"/answers"] = pack(torch.where(prediction > 0, -q, q)).short().cpu()
    return result


def report(locked, truth, seeds):
    """Aggregate over writer seeds, then compare paired whole worlds."""
    worlds, actions, queries = truth.shape
    rates, picks = {}, {}
    arms = {}
    for arm in ARMS:
        rates[arm], picks[arm] = {}, {}
        accuracy = {}
        for policy in POLICIES:
            prefix = [f"{arm}/{s}/{policy}/" for s in seeds]
            answers, selected = [torch.stack([locked[p+k] for p in prefix])
                                 for k in ("answers", "choices")]
            if (answers.shape != (len(seeds), worlds*actions, queries)
                    or selected.shape != (len(seeds), worlds*actions, 4)
                    or not ((selected >= 0) & (selected < 4)).all()
                    or not ((answers >= 0) & (answers < 1 << BITS)).all()):
                raise ValueError("Invalid locked exploration decisions")
            hits = answers.view(len(seeds), worlds, actions, queries).eq(truth)
            by_seed = hits.double().mean((2, 3))
            rates[arm][policy] = by_seed.mean(0)
            picks[arm][policy] = selected
            accuracy[policy] = dict(**summarize(by_seed.mean(0)), by_seed=by_seed.mean(1).tolist())
        pairs = tuple(combinations(POLICIES, 2))
        paired = {f"{b}_minus_{a}": bootstrap(rates[arm][b] - rates[arm][a]) for a,b in pairs}
        agreement = {f"{a}_{b}": float(picks[arm][a].eq(picks[arm][b]).double().mean()) for a,b in pairs}
        arms[arm] = dict(accuracy=accuracy, paired=paired, agreement=agreement)
    return dict(offset=OFFSET, worlds=worlds, actions=actions, queries=queries, seeds=list(seeds),
                initial_examples=4, sets=4, choices_per_set=4, final_examples=8,
                random_seed=RANDOM_SEED, arms=arms,
                wide_minus_restricted={p:bootstrap(rates["wide"][p]-rates["restricted"][p])
                                       for p in POLICIES},
                wide_restricted_agreement={p:float(picks["wide"][p].eq(picks["restricted"][p]).double().mean())
                                           for p in POLICIES})


def _cases(worlds):
    # Return no query outcomes. Regenerate the grading key after locking.
    data = panels("cpu", worlds=worlds, offset=OFFSET)
    return tuple(t.flatten(0, 1) for t in (data.x[:, :, :20], data.y[:, :, :20], data.q))


@torch.inference_mode()
def run(root, device="cuda"):
    from .wide_world_exam import learner
    plan = json.loads((root/"plan.json").read_text(encoding="utf-8"))
    if not (root/"complete.json").exists():
        raise RuntimeError("Finish the practice phase before exploration")
    seeds, worlds = plan["seeds"], plan["worlds"]
    if abs(plan["offset"]-OFFSET) < worlds*len(FAMILIES):
        raise ValueError("Exploration worlds overlap the main exam")
    output = root/"explore.json"
    lock = root/"explore-decisions.safetensors"
    if output.exists() or lock.exists():
        raise FileExistsError("Exploration decisions already exist")
    x, y, q = _cases(worlds)
    gen = torch.Generator().manual_seed(RANDOM_SEED)
    random_choices = torch.randint(4, (len(x), 4), generator=gen, device="cpu")
    batches = tuple(t.to(device).split(96) for t in (x, y, q, random_choices))
    decisions = {}
    for arm in ARMS:
        for seed in seeds:
            cycle = 0 if arm == "initial" else plan["cycles"]
            policy = "restricted" if arm == "initial" else arm
            writer, table = learner(root, seed, cycle, policy, device)
            chunks = [predict(writer, table, *batch) for batch in zip(*batches, strict=True)]
            for key in chunks[0]:
                decisions[f"{arm}/{seed}/{key}"] = torch.cat([row[key] for row in chunks])
            print("Exploration completed", arm, seed, flush=True)
    save_new(root, "explore-decisions", decisions)
    truth = pack(panels("cpu", worlds=worlds, offset=OFFSET).truth)
    results = report(load_file(lock), truth, seeds)
    dump(output, results)
    for arm, summary in results["arms"].items():
        print(arm, {p: round(100*v["mean"], 3) for p,v in summary["accuracy"].items()})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.store, args.device)
