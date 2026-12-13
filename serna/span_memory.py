"""Small open-vocabulary fast-weight writer. No passage or id buffer survives a write."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .association_trial import delta_write
from .reading import Question, NAMES, PLACES, _normalize
from .revision_trial import BLIND_NAMES

# The full regional checkpoint has eight 128 x 128 fast-weight slots.
KEY, WIDTH, LIMIT = 128, 80, 11
CAPACITY = 8 * KEY
RESERVED = set(("brewery factory airport hotel market farm beach station garage theater chapel bank "
                "temple zoo port depot zelvo mavik tazun kelro nupel rixam lodvi befro vunal gazit "
                "pexil jorva sifek wemur dalpo huvex museum attic harbor cinema bakery stadium office bridge").split())


def curriculum(n=2400, seed=339, *, diverse=False):
    variant = random.Random(seed+1)
    rng = random.Random(seed)
    # Arbitrary names and destinations. Disjoint from both transfer sets.
    banned = set(BLIND_NAMES) | set("Nora Owen Jules Ella Zoe Ivan Lucas Clara Rita Theo".split())
    names = sorted({a+b+c for a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for b in "aeiou"
                    for c in ("ra", "lie", "vin", "m", "n", "sa", "ck", "tan", "dy", "ve", "lo", "ki")}
                   .union(NAMES) - banned)
    places = sorted(set(PLACES) | ({"".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(3, 7)))
                                     for _ in range(3000)} - RESERVED - {"unknown"}))
    rows = []
    for _ in range(n):
        a, b, c, missing = rng.sample(names, 4)
        x, y, z, w = rng.sample(places, 4)
        if rng.random() < .15:
            x, y, z, w = rng.sample(PLACES, 4)
        style = rng.choice(("{n} went to the {p}.", "{n} walked to the {p}.", "{n} visited the {p}.",
                            "{n} is in the {p}.", "The {p} is where {n} went.",
                            "The {p} was visited by {n}."))
        ask = rng.choice(("Where is {}?", "Where did {} go?", "Where can you find {}?"))
        parts = [(a, x), (b, y), (c, z)]
        rng.shuffle(parts)
        texts = [style.format(n=who, p=where) for who, where in parts]
        after = rng.randrange(parts.index((a, x)) + 1, 4)
        texts.insert(after, rng.choice(("Then {n} walked to the {p}.", "{n} went to the {p}.",
                                       "The {p} is where {n} went.")).format(n=a, p=w))
        if diverse:
            # Vary surface structure independently of the bindings, without
            # selecting names or template choices from a validation split.
            clauses = ("", ", despite the rain,", ", who had been out since breakfast,",
                       ", after finishing a very large lunch with friends,", ", with a little dog,")
            forms = ("{n}{c} went to the {p}.", "{n}{c} visited the {p}.",
                     "In the morning, {n}{c} came to the {p}.", "So {n}{c} chose the {p}.",
                     "The {p} is where {n} went.", "The {p} is the usual stop for {n}.",
                     "The {p} was chosen by {n}.", "The {p} had a visit from {n}.")
            arrangements = parts.copy()
            arrangements.insert(after, (a, w))
            for i, (person, place) in enumerate(arrangements):
                if variant.random() < .74:
                    texts[i] = variant.choice(forms).format(n=person, p=place, c=variant.choice(clauses))
            if variant.random() < .6:
                ask = variant.choice(("Where would I look for {}?", "What place did {} choose?",
                                      "Where did you last see {}?", "Can we locate {}?",
                                      "Do you know the whereabouts of {}?"))
        text = " ".join(texts)
        queries = [(a, w, "revised"), (b, y, "stable"), (c, z, "stable"), (missing, "unknown", "unknown")]
        rng.shuffle(queries)
        rows.extend(Question(text, ask.format(who), (label,), kind) for who, label, kind in queries)
    return rows


def load_source(path, device):
    info = json.loads(path.with_suffix(".json").read_text())
    overlay = Path(info["source"])
    if hashlib.sha256((overlay/"report.json").read_bytes()).hexdigest() != info["source_digest"]:
        raise ValueError("Overlay changed since feature collection")
    return load_file(path, device=device), Tokenizer.from_file(str(overlay/"tokenizer.json"))


def sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def pack(tok, texts, device):
    ids = [torch.tensor(t.ids, dtype=torch.long) for t in tok.encode_batch(texts, add_special_tokens=False)]
    return nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=tok.token_to_id("<pad>")).to(device)


def passages(tok, texts, device):
    chunks = [sentences(text) for text in texts]
    if len({len(x) for x in chunks}) != 1:
        raise ValueError("Batch passages by number of sentences")
    values = pack(tok, [" " + s for row in chunks for s in row], device)
    return values.reshape(len(chunks), len(chunks[0]), -1)


def questions(tok, texts, device):
    return pack(tok, [" " + s for s in texts], device)


def labels(tok, items, device):
    eos, pad = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
    ys = [item.ids + [eos] for item in tok.encode_batch([" " + q.answers[0] for q in items],
                                                        add_special_tokens=False)]
    if max(map(len, ys)) > LIMIT:
        raise ValueError("An answer exceeds the fast-weight readout capacity")
    return torch.tensor([row + [pad]*(LIMIT-len(row)) for row in ys], device=device)


def unique_passages(rows):
    blocks = [rows[i:i+4] for i in range(0, len(rows), 4)]
    if any(len(b) != 4 or any(r.passage != b[0].passage for r in b) for b in blocks):
        raise ValueError("Expected four questions about the same experience")
    return [b[0].passage for b in blocks]


class SpanWriter(nn.Module):
    """Neural key extraction and content-preserving writes of ordered token features."""
    def __init__(self, cache, pad, eos, *, additive=False):
        super().__init__()
        self.pad = pad
        self.eos = eos
        self.additive = additive
        # Use Serena features for salience, and fixed distributed token codes for
        # identity. The codebook is independent of the training and test labels.
        table = F.linear(cache["embedding"].float(), cache["observe_projection.weight"][:96].float())
        table = F.layer_norm(table, (96,))
        table[pad] = 0
        self.register_buffer("features", table, persistent=False)
        rng = torch.Generator().manual_seed(9157)
        key_codes = F.normalize(torch.randn(len(table), KEY, generator=rng), dim=1)
        codes = F.normalize(torch.randn(len(table), WIDTH, generator=rng), dim=1)
        self.register_buffer("keys", key_codes, persistent=False)
        self.register_buffer("codes", codes, persistent=False)
        self.context = nn.Sequential(nn.Conv1d(96, 96, 5, padding=2), nn.SiLU(),
                                     nn.Conv1d(96, 64, 3, padding=1), nn.SiLU(), nn.Conv1d(64, 4, 1))
        self.fallback = nn.Parameter(torch.randn(LIMIT, WIDTH) * .03)
        self.cutoff = nn.Parameter(torch.tensor(.5))
        self.log_scale = nn.Parameter(torch.tensor(2.6))

    def features_and_keys(self, ids, query=False):
        valid = ids.ne(self.pad)
        x = self.features[ids].transpose(1, 2)
        # At deployment even a singleton must see a complete right boundary.
        # An extra zero covers the final convolution's one-step lookahead,
        # independent of the longest sentence that happened to share the batch.
        if not self.training:
            x = F.pad(x, (0, 1))
        features = self.context(x).transpose(1, 2)[:, :ids.size(1)]
        # Soft token salience, with shared identity codes for reading and writing.
        weight = features[..., int(query)].sigmoid() * valid
        key = F.normalize((weight[:, None] @ self.keys[ids]).squeeze(1), dim=-1)
        return key, features, valid

    def encode(self, ids):
        key, local, valid = self.features_and_keys(ids)
        start = local[..., 2].masked_fill(~valid, -torch.inf).softmax(1)
        end = local[..., 3].sigmoid().masked_fill(~valid, 1.)
        code = torch.lerp(self.codes[ids], self.codes[self.eos], end[..., None])
        # Soft span starts. Each offset reads the next position of the same
        # completed event. No labeled span boundaries or answer IDs are given.
        extra = self.codes[self.eos].expand(len(ids), LIMIT-1, -1)
        windows = torch.cat((code, extra), 1).unfold(1, LIMIT, 1)
        offsets = torch.einsum("bt,btwl->blw", start, windows)
        value = torch.cat((key, offsets.flatten(1)), dim=1)
        return key, F.pad(value, (0, CAPACITY-value.size(1)))

    def write(self, events, prior=None):
        b, t, _ = events.shape
        k, v = self.encode(events.flatten(0, 1))
        k, v = k.view(b, t, KEY), v.view(b, t, CAPACITY)
        old = None if prior is None else self.unpack(prior)
        if self.additive:
            new = k.transpose(1, 2) @ v
        else:
            if old is not None:
                v = v - k @ old
            new = delta_write(k, v, k.new_ones(b, t, 1))
        matrix = new if old is None else old + new
        return matrix.transpose(1, 2).reshape(b, 8, KEY, KEY).contiguous()

    @staticmethod
    def unpack(memory):
        if memory.shape[1:] != (8, KEY, KEY):
            raise ValueError("Wrong regional fast-weight dimensions")
        return memory.flatten(1, 2).transpose(1, 2)

    def read(self, memory, query_ids):
        # Less memory traffic for multiple queries of the same stored event.
        b = len(memory)
        q, _, _ = self.features_and_keys(query_ids, query=True)
        retrieved = (q.reshape(b, -1, KEY) @ self.unpack(memory)).flatten(0, 1)
        evidence = (retrieved[:, :KEY] * q).sum(-1)
        confidence = (15. * (evidence - self.cutoff)).sigmoid()
        codes = retrieved[:, KEY:KEY+LIMIT*WIDTH].view(-1, LIMIT, WIDTH)
        value = torch.lerp(F.normalize(self.fallback, dim=-1), codes, confidence[:, None, None])
        scores = self.log_scale.exp().clamp(max=40) * (value @ self.codes.T)
        return scores, confidence


def decode(tok, scores):
    prediction = scores.argmax(-1).tolist()
    eos = tok.token_to_id("<eos>")
    return [tok.decode(row[:row.index(eos)] if eos in row else row).strip() for row in prediction]


def metrics(rows, guesses):
    if len(rows) % 4:
        raise ValueError("Need complete groups")
    good = [bool(_normalize(g)) and _normalize(g) == _normalize(q.answers[0])
            for q, g in zip(rows, guesses, strict=True)]
    kinds = {k: [int(sum(ok for ok, q in zip(good, rows) if q.family == k)),
                 sum(q.family == k for q in rows)] for k in sorted({q.family for q in rows})}
    return dict(n=len(rows), exact=sum(good), complete=sum(all(good[i:i+4]) for i in range(0, len(good), 4)),
                kinds=kinds, errors=[dict(question=q.question, expected=q.answers[0], actual=g)
                                     for ok, q, g in zip(good, rows, guesses) if not ok][:4])

def fit(model, x, q, y, steps, seed, batch=32):
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    losses = []
    for step in range(steps):
        i = torch.randint(len(x), (batch,), generator=rng).to(x.device)
        opt.zero_grad(set_to_none=True)
        mem = model.write(x[i])
        scores, _ = model.read(mem, q[i].flatten(0, 1))
        loss = F.cross_entropy(scores.flatten(0, 1), y[i].flatten(), ignore_index=model.pad)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == steps-1:
            losses.append(round(loss.item(), 4))
    return losses


def make_model(cache, tok, device, additive=False):
    return SpanWriter(cache, tok.token_to_id("<pad>"), tok.token_to_id("<eos>"),
                      additive=additive).to(device)


@torch.no_grad()
def test(model, tok, splits, device):
    result = {}
    for name, rows in splits.items():
        x = passages(tok, unique_passages(rows), device)
        queries = questions(tok, [r.question for r in rows], device)
        logits, prob = model.read(model.write(x), queries)
        guessed = decode(tok, logits)
        result[name] = metrics(rows, guessed)
    return result


def run(args):
    from .memory_challenge import challenges
    torch.set_num_threads(3)
    cache, tok = load_source(args.cache, args.device)
    data = curriculum(diverse=args.diverse)
    x = passages(tok, unique_passages(data), args.device)
    q = questions(tok, [r.question for r in data], args.device).view(len(x), 4, -1)
    y = labels(tok, data, args.device).view(len(x), 4, -1)
    print("training shapes", x.shape, q.shape, y.shape, flush=True)
    # Development panels have different draws from the final audit.
    splits = challenges(n=40, seed=10191)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in args.seeds:
        for mode in args.modes:
            torch.manual_seed(seed)
            model = make_model(cache, tok, args.device, mode=="add")
            t0 = time.perf_counter()
            losses = fit(model, x, q, y, args.steps, seed)
            seconds = time.perf_counter()-t0
            scores = test(model.eval(), tok, splits, args.device)
            save_file(model.state_dict(), args.output/f"{mode}-{seed}.safetensors")
            results.append(dict(seed=seed, mode=mode, diverse=args.diverse, steps=args.steps, train_seconds=seconds,
                                parameters=sum(p.numel() for p in model.parameters()), losses=losses, dev=scores))
            (args.output/"report.json").write_text(json.dumps(results, indent=2, allow_nan=False))
            print(seed, mode, round(seconds, 2), losses,
                  [(k, v["complete"], v["exact"]) for k, v in scores.items()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diverse", action="store_true", help="Vary syntax and include intervening clauses")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--modes", choices=["add", "delta"], nargs="+", default=["add", "delta"])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.steps <= 0 or args.output.exists():
        p.error("Use a new path and a positive number of steps")
    run(args)
