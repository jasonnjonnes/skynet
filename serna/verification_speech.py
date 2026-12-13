"""Obtain supervised edit outcomes from disjoint, local first-token associations."""
import argparse
import json
from pathlib import Path

import torch

from .custom_io import load_checkpoint
from .language import _overlay_report, _apply_language_weights
from .learning_curve import save_new
from .retention_probe import versions
from .span_memory import load_source
from .subconscious_regional import RegionalLearner
from .subconscious_sleep import writer
from .subconscious_regional import make_reader, propose
from .world_sensor import WORDS


def with_overlay(args, device):
    _, tok = load_source(args.cache, "cpu")
    source = Path(json.loads(args.cache.with_suffix(".json").read_text())["source"])
    _overlay_report(args.base, source)
    print("Loading base and language overlay", source, flush=True)
    model, metadata = load_checkpoint(args.base, device)
    _apply_language_weights(model, source)
    return model.eval().requires_grad_(False), dict(metadata, language_source=str(source)), tok


@torch.no_grad()
def collect(args):
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.8)
    model, _, tok = with_overlay(args, device)
    print("Packing regional weights", flush=True)
    model.enable_batched()
    torch.cuda.empty_cache()
    print("Collecting examples", flush=True)
    before = versions(model)
    system = RegionalLearner(model, writer(args.source, 7, 1000, device),
                             vocabulary=tok.get_vocab_size())
    # Separate people, locations and phrasings from the 15 final test associations.
    train = "Otis Ira Rosa Warren Finn Theo Hugo Omar Angel Nell Leo Nico Sean Erik Hall Jake".split()
    val = "Drew Gwen Abel Dawn Luis Gina Joan Jade".split()
    data = {}
    for split, people, words, batches in (
            ("train", train, WORDS["train_state"], 4), ("val", val, WORDS["guard_state"], 1)):
        ids = sorted({tok.encode(" "+w, add_special_tokens=False).ids[0] for w in words})
        rows = []
        batch = 64
        rng = torch.Generator().manual_seed(808004 + batches)
        for i in range(batches):
            names = [people[j] for j in torch.randint(len(people), (batch,), generator=rng).tolist()]
            def cue(pattern):
                return make_reader(system, tok, [pattern.format(n) for n in names])
            ix = torch.randint(len(ids), (batch,), generator=rng)
            offset = torch.randint(1, len(ids), (batch,), generator=rng)
            target = torch.tensor(ids)[ix].to(device)
            wrong = torch.tensor(ids)[(ix+offset) % len(ids)].to(device)
            # Clean, contradictory, and consistently misleading observations.
            bad = torch.randint(0, 5, (batch,), generator=rng)
            order = torch.rand(batch, 4, generator=rng).argsort(1)
            observations = [(cue(t), torch.where((order[:, j] < bad).to(device), wrong, target))
                            for j,t in enumerate(("{} visited the", "{} ran to the",
                                                   "Once {} saw the", "{} came to the"))]
            prior = system.empty(batch)
            proposal, x = propose(system, observations, prior)

            def gains(pattern, expected, slow=False):
                read = cue(pattern)
                def score(memory):
                    return read(memory).logits.log_softmax(-1).gather(1, expected[:,None]).flatten()
                return score(proposal.reset_to_slow() if slow else proposal)-score(prior)

            # Reference labels below are available only to the offline trainer.
            related = gains("{} hurried to the", target)
            other = gains("{} found a new", wrong)
            transfer = gains("Where was {}? In the", target)
            durable = gains("Where was {}? In the", target, True)
            y = torch.stack((related>0, other<0, transfer>0, durable>0), 1).float()
            rows.append((x.cpu(), y.cpu()))
            print(split, i, y.mean(0).tolist(), flush=True)
        data[split+"_x"], data[split+"_y"] = [torch.cat(v) for v in zip(*rows)]
    if versions(model) != before:
        raise RuntimeError("Regional checkpoint changed")
    save_new(args.store, "speech", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--base", type=Path, default=Path(".serna/serena-regional"))
    torch.set_num_threads(3)
    collect(p.parse_args())
