"""Deposit a neural address before revision and read it back from the revised draft."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from .custom import REGIONS
from .memory_bridge import RecallBridge
from .reasoning import ReasoningLoop
from .span_memory import LIMIT, decode, load_source
from .two_fact import KEY, encode, from_file, score, texts


class LinkedRecall:
    """No answer strings or task-specific intermediate labels enter either hook.

    Entry cue comes from the tokenized question. Each output offset occupies a
    parallel lane with the same causal prefix. Only the last valid position
    receives the first association. A second read needs the address carried
    through the draft. It never receives the initial lookup as a side channel.
    """
    def __init__(self, net, bank, queries, bridge, table, *, intervention=None):
        self.net, self.bank = net, bank
        self.queries, self.bridge, self.table = queries, bridge, table
        self.start = REGIONS.index("memory") * (table.size(1)//len(REGIONS))
        self.address = slice(self.start, self.start+KEY)
        self.certainty = self.start+KEY
        self.intervention = intervention
        self.reads = 0

    @staticmethod
    def indices(draft, valid):
        i = torch.arange(len(draft), device=draft.device)
        last = valid.sum(1)-1 if valid is not None else torch.full_like(i, draft.size(1)-1)
        return i, last

    def mix(self, x, payload, confidence):
        # One distribution over the complete active vocabulary per lane.
        logits = self.net.scale.exp().clamp(max=40.) * (payload @ self.net.codes.T)
        fused, _ = self.bridge(x, logits, confidence, self.table)
        return fused.to(x.dtype)

    @torch.autocast('cuda', enabled=False)
    def before(self, draft, valid):
        self.reads += 1
        key = self.net.query(self.queries)
        nxt, payload, trust = self.net.lookup(self.bank, key)
        i, pos = self.indices(draft, valid)
        trust_lanes = trust.repeat_interleave(LIMIT)
        payload = torch.lerp(F.normalize(self.net.fallback, dim=1), payload, trust[:, None, None])
        carrier = self.mix(draft[i, pos], payload.flatten(0, 1), trust_lanes)
        # Encode in a bounded region of the memory subspace. Preserve the
        # reasoning, monitoring and language channels for the real review.
        carrier[:, self.address] = (12*nxt.repeat_interleave(LIMIT, 0)).to(draft.dtype)
        carrier[:, self.certainty] = (6*(2*trust_lanes-1)).to(draft.dtype)
        updated = draft.clone()
        updated[i, pos] = carrier
        return updated

    @torch.autocast('cuda', enabled=False)
    def revise(self, draft, valid, iteration):
        if iteration != 0:
            return draft
        self.reads += 1
        i, pos = self.indices(draft, valid)
        x = draft[i, pos]
        cue = x[:, self.address].float()
        trust = (.5 + x[:, self.certainty].float()/12).clamp(0, 1)
        if self.intervention is not None:
            # Causal intervention on the address only. Leave the bank, question,
            # prior confidence, candidate words and native residual intact.
            cue = self.intervention
        _, payload, confidence = self.net.lookup(self.bank, cue, trust)
        slot = i % LIMIT
        code = torch.lerp(F.normalize(self.net.fallback, dim=1)[slot], payload[i, slot],
                          confidence[:, None])
        output = draft.clone()
        output[i, pos] = self.mix(x, code, confidence)
        return output


def frozen_parts(args):
    device = args.device
    cache, tok = load_source(args.cache, device)
    info = json.loads(args.cache.with_suffix(".json").read_text())
    with safe_open(args.drafts, framework="pt") as f:
        meta = f.metadata()
    if meta["digest"] != info["source_digest"]:
        raise ValueError("Cached questions use a different regional model")
    index = {q:i for i, q in enumerate(json.loads(meta["questions"]))}
    raw = load_file(args.drafts, device=device)
    table = raw["table"]
    if not torch.equal(table, cache["embedding"]):
        raise ValueError("Incompatible speech head")
    reasoner = ReasoningLoop(table.size(1), REGIONS).to(device)
    reasoner.load_state_dict({k[9:]:v for k,v in raw.items() if k.startswith("reasoner.")})
    bridge = RecallBridge().to(device)
    bridge.load_state_dict(load_file(args.bridge, device=device))
    return (cache, tok, index, raw, table, reasoner.eval().requires_grad_(False),
            bridge.eval().requires_grad_(False))


def final_logits(selected, mask, table):
    i, pos = LinkedRecall.indices(selected, mask)
    return F.linear(selected[i, pos].float(), table).view(-1, LIMIT, len(table))


def review_batch(parts, net, bank, words, mode, replacement=None):
    cache, tok, index, raw, table, loop, bridge = parts
    ids = torch.tensor([index[q] for q in words], device=table.device).repeat_interleave(LIMIT)
    initial, mask = raw["initial"][ids], raw["valid"][ids]
    queries = encode(tok, words, table.device)
    substitute = None
    if replacement is not None:
        other = LinkedRecall(net, replacement, queries, bridge, table)
        carrier = other.before(initial, mask)
        cols = other.indices(carrier, mask)
        substitute = carrier[cols][:, other.address]
    hooks = LinkedRecall(net, bank, queries, bridge, table, intervention=substitute)
    start = hooks.before(initial, mask)
    if mode == "bypass":
        # Same memory operations without any native computation between reads.
        selected = hooks.revise(start, mask, 0)
        depth = torch.zeros(len(ids), device=ids.device)
    else:
        selected, trace = loop(start, mask, max_revisions=0 if mode=="zero" else 1,
                               force=mode!="auto", after_revision=None if mode=="blocked" else hooks.revise)
        depth = trace.depth[hooks.indices(selected, mask)]
    return decode(tok, final_logits(selected, mask, table)), depth.sum().item()


@torch.no_grad()
def run(args):
    from .two_fact_audit import cases
    torch.set_num_threads(3)
    panels = cases()
    parts = frozen_parts(args)
    cache, tok = parts[:2]
    record = {}
    for name in args.names:
        net = from_file(cache, tok, args.models / f"{name}.safetensors", args.device)
        matrices = [load_file(args.store/f"{name}-{k}.safetensors", device=args.device)
                    for k in ("ownership", "parking")]
        def bank(key):
            return torch.cat([m[key][:args.count] for m in matrices], dim=1)
        base = bank("standard")
        variants = {"forced":base, "auto":base, "zero":base, "blocked":base,
                    "bypass":base, "patched":base, "owner_only":matrices[0]["standard"][:args.count],
                    "parking_only":matrices[1]["standard"][:args.count]}
        variants.update({k:bank(k) for k in panels if k != "standard"})
        scores = {}
        for mode, weights in variants.items():
            items = panels[mode if mode in panels else "standard"][:args.count]
            guesses, depth = [], 0.
            for i in range(0, len(items), 4):
                prompts = texts(items[i:i+4], "questions")
                patch = bank("rotate_owners")[i:i+4] if mode=="patched" else None
                predicted, count = review_batch(parts, net, weights[i:i+4], prompts, mode, patch)
                guesses.extend(predicted)
                depth += count
            summary = score(guesses, texts(items, "answers"))
            summary.update(revised_fraction=depth/(LIMIT*len(guesses)), predictions=guesses)
            if mode=="patched":
                summary["alternative"] = score(guesses, texts(panels["rotate_owners"][:args.count], "answers"))
            scores[mode] = summary
        print(name, {k:(r["exact"], r["complete"]) for k,r in scores.items()},
              "auto", scores["auto"]["revised_fraction"], flush=True)
        record[name] = scores
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("cache","drafts","bridge","models","store","output"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--names", nargs="+", default=["joint-7", "final-7"])
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--count", type=int, default=16)
    args = p.parse_args()
    if args.output.exists() or not 0 < args.count <= 64:
        p.error("Use a new path and 1-64 groups")
    run(args)
