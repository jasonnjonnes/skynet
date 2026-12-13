"""Verify a temporary regional edit using only the tokens already observed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .custom_io import load_checkpoint
from .retention_probe import dump, versions
from .span_memory import load_source
from .subconscious_probe import first_tokens
from .subconscious_regional import _score, make_reader, propose, adjudicate
from .verification import select_memory


VERSION = 1
REPORT = f"verified-regional-v{VERSION}.json"
NAMES = ("Ana", "Jo", "Dan", "Ben", "Jen", "Max", "Kai", "Mia",
         "Eli", "Sam", "Tom", "Ava", "Lee", "Zoe", "Roy", "Ivy")
OBSERVATIONS = ("{} walked to the", "Today {} went to the",
                "{} arrived at the", "Yesterday {} walked to the")


def _gate_report(review):
    return dict(accept=int(review.accept.sum()), reject=int(review.reject.sum()),
                defer=int(review.defer.sum()), probabilities=review.probabilities.tolist(),
                accepted=review.accept.tolist())


@torch.no_grad()
def _panel(read, target, prior, candidate, selected, review):
    never = select_memory(prior, candidate, torch.zeros_like(review.accept))
    states = dict(base=None, fast=candidate, veto=selected, slow=candidate.reset_to_slow(),
                  slow_veto=selected.reset_to_slow(), never=never)
    logits = {arm: read(memory).logits for arm, memory in states.items()}
    if not torch.equal(logits["base"], logits["never"]):
        raise RuntimeError("Rolling back all edits failed to restore baseline logits")
    baseline = -_score(logits["base"], target)
    scores = {}
    for arm, values in logits.items():
        nll = -_score(values, target)
        gain = baseline - nll
        scores[arm] = dict(nll=float(nll.mean()), gain=float(gain.mean()),
                           improved=int((gain > 0).sum()), worsened=int((gain < 0).sum()),
                           top1=int((values.argmax(-1) == target).sum()), gains=gain.tolist())
    return scores


@torch.no_grad()
def evaluate(system, tok):
    """Replicate the primary first-token probe, with independent matched and shuffled votes."""
    model = system.model
    if (system.optimizer is not model.native_writer or model.training
            or any(p.requires_grad for p in model.parameters())):
        raise ValueError("Use the integrated frozen model and its native writer")
    for module in (model.native_writer, model.verifier):
        if module.training or any(p.dtype != torch.float32 for p in module.parameters()):
            raise ValueError("The native writer and verifier must be frozen FP32 modules")
    before = versions(model)
    tokens = first_tokens(tok)
    n = min(len(tokens)//2, len(NAMES))
    device = model.tokens.weight.device
    targets = torch.tensor(tokens[:n], device=device)

    def reader(template):
        return make_reader(system, tok, [template.format(name) for name in NAMES[:n]])

    training = [reader(prompt) for prompt in OBSERVATIONS]
    prior = system.empty(n)
    proposals, gates = {}, {}
    for label, observed in (("matched", targets), ("shuffled", targets.roll(1))):
        candidate, features = propose(system, [(read, observed) for read in training], prior)
        selected, review = adjudicate(system, prior, candidate, features)
        proposals[label] = (prior, candidate, selected, review)
        gates[label] = _gate_report(review)
        print(label, {k: gates[label][k] for k in ("accept", "reject", "defer")}, flush=True)

    # Evaluate only after both votes. Shuffled writes face the original target.
    reworded = reader("Where did {} go? To the")
    other = torch.tensor(tokens[-n:], device=device)
    panels = {}
    for label, read, target, branch in (
            ("familiar", training[0], targets, "matched"),
            ("reworded", reworded, targets, "matched"),
            ("shuffled", reworded, targets, "shuffled"),
            ("unrelated", reader("{} drew a picture of a"), other, "matched")):
        panels[label] = _panel(read, target, *proposals[branch])
        print(label, "NLL and top1", {k: (round(v["nll"], 6), v["top1"])
                                      for k, v in panels[label].items()}, flush=True)
    if before != versions(model):
        raise RuntimeError("A frozen model parameter changed")
    return dict(version=VERSION, contexts=n, vocabulary=tok.get_vocab_size(), gates=gates,
                panels=panels, exact_rollback=True, parameters_unchanged=True)


def checkpoint_tokenizer(checkpoint):
    from tokenizers import Tokenizer
    contents = (checkpoint / "tokenizer.json").read_bytes()
    if sha256(contents).hexdigest() != (checkpoint / "tokenizer.sha256").read_text().strip():
        raise ValueError("Unexpected tokenizer contents")
    return Tokenizer.from_str(contents.decode("utf-8"))


def run(args):
    path = args.store / REPORT
    if path.exists():
        raise FileExistsError(path)
    args.store.mkdir(parents=True, exist_ok=True)
    if args.cache is None:
        tok = checkpoint_tokenizer(args.checkpoint)
    else:
        cache, tok = load_source(args.cache, "cpu")
        del cache
    torch.cuda.set_per_process_memory_fraction(.8)
    model, metadata = load_checkpoint(args.checkpoint, torch.device("cuda"))
    if "verifier_version" not in metadata:
        raise ValueError("Expected a checkpoint with trained native writer and verifier")
    model.eval().requires_grad_(False)
    model.enable_batched()
    torch.cuda.empty_cache()
    digest = (json.loads(args.cache.with_suffix(".json").read_text())["source_digest"]
              if args.cache is not None else metadata["language_digest"])
    if (metadata.get("language_digest") != digest
            or metadata.get("active_tokens") != tok.get_vocab_size()):
        raise ValueError("Tokenizer and verified checkpoint do not match")
    system = model.verified_learner(tok.get_vocab_size())
    result = evaluate(system, tok)
    result.update(checkpoint=str(args.checkpoint.resolve()), verifier_version=metadata["verifier_version"],
                  source_digest=digest)
    dump(path, result)
    print("Saved", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    for arg in ("checkpoint", "store"):
        parser.add_argument("--" + arg, type=Path, required=True)
    torch.set_num_threads(3)
    run(parser.parse_args())
