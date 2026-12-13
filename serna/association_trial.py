"""Isolated neural writer/reader trial with Serena's frozen input and output weights.

Only the matrix survives the passage. No gold choices, names or location lists
are passed to the neural path at evaluation. All trainable weights are new.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from .reading import Question, NAMES, PLACES, paired_curriculum, _normalize


@dataclass
class Bundle:
    passage: torch.Tensor
    question: torch.Tensor
    answer: torch.Tensor
    items: list


def signature(q):
    names = tuple(sorted(n for n in NAMES if any(n + " " + v in q.passage
                                                  for v in ("went", "walked", "headed"))))
    places = tuple(sorted(part.split(" to the ")[-1] for part in q.passage.strip(".").split(". ")
                          if " to the " in part))
    if len(names) != 2 or len(places) != 2:
        raise ValueError("Unexpected location construction")
    return names, places


def factorial(people, places, distractor, verb, question, first):
    """Cross two bindings with two queries. No single cue predicts an answer."""
    result = []
    for order in (people, people[::-1]):
        sentences = " ".join(f"{n} {verb} the {p}." for n, p in zip(order, places))
        passage = f"{distractor} {sentences}" if first else f"{sentences} {distractor}"
        for name in people:
            result.append(Question(passage, question.format(name), (places[order.index(name)],), "location"))
    return result


def datasets(seed, n=96):
    from .region_audit import question_swaps
    train, test = paired_curriculum(seed)
    training = list(question_swaps(train))
    held = list(question_swaps(test))
    forbidden = {signature(q) for q in train + test if q.family == "location"}
    rng = random.Random(93482)
    # Reserve unseen name/location combinations, including against Serena's old paired curriculum.
    splits = dict(train=training, original=held, fresh=[], reworded=[], new_names=[])
    novel = ("Nora", "Owen", "Jules", "Ella", "Zoe", "Ivan", "Lucas", "Clara", "Rita", "Theo")
    while len(splits["fresh"]) < 4 * n:
        a, b, third = rng.sample(NAMES, 3)
        x, y, other = rng.sample(PLACES, 3)
        sig = tuple(sorted((a, b))), tuple(sorted((x, y)))
        if sig in forbidden:
            continue
        forbidden.add(sig)
        distractor = f"{third} is in the {other}."
        first = rng.choice((True, False))
        verb = rng.choice(("went to", "walked to", "headed to"))
        q = rng.choice(("Where is {}?", "Where did {} go?", "Where can you find {}?"))
        splits["fresh"] += factorial((a, b), (x, y), distractor, verb, q, first)
        splits["reworded"] += factorial((a, b), (x, y), distractor, rng.choice(("arrived at", "entered")),
                                        rng.choice(("Where did {} arrive?", "Which place did {} visit?")), first)
        splits["new_names"] += factorial(rng.sample(novel, 2), (x, y), distractor, verb, q, first)
    return splits


def encoded(tok, rows, device):
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")

    def pack(text, end=False):
        values = tok.encode_batch(text, add_special_tokens=False)
        ids = [torch.tensor(item.ids + ([eos] if end else [])) for item in values]
        return nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad).to(device)

    return Bundle(pack(["Passage: " + q.passage for q in rows]),
                  pack(["Question: " + q.question for q in rows]),
                  pack([" " + q.answers[0] for q in rows], True), rows)


def delta_write(key, value, strength):
    """Batch form of M += beta k (v - k^T M)^T for a single short event."""
    # Row i receives only corrections for j < i. Crucially, do not decay
    # unrelated keys or supply a hand-selected name/location alignment.
    interaction = torch.tril((key @ key.transpose(1, 2)) * strength, diagonal=-1)
    corrections = torch.linalg.solve_triangular(interaction, strength * value, upper=False, unitriangular=True)
    return key.transpose(1, 2) @ corrections


class Association(nn.Module):
    """Learned event encoder, fast-weight matrix, and full-vocabulary readout."""
    def __init__(self, cache, pad, *, ordered=True, d=128, delta=False):
        super().__init__()
        embedding = cache["embedding"]
        self.pad = pad
        self.ordered = ordered
        self.delta = delta
        self.register_buffer("words", embedding, persistent=False)
        table = F.linear(embedding, cache["observe_projection.weight"][:d])
        table = F.layer_norm(table, (d,))
        table[pad] = 0
        self.register_buffer("features", table, persistent=False)
        # Shared token keys. Learn which spans to bind or query from the
        # completed event, without passing any selected token positions.
        self.keys = nn.Linear(d, d, bias=False)
        self.salience = nn.Sequential(nn.Linear(d, d//2), nn.SiLU(), nn.Linear(d//2, 1))
        self.query = nn.Sequential(nn.Linear(d, d//2), nn.SiLU(), nn.Linear(d//2, 1))
        self.mix = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k, padding=k) for k in (1, 2, 4, 8))
        self.norm = nn.LayerNorm(d)
        self.values = nn.Linear(d, d, bias=False)
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.Tanh())
        self.decoder = nn.GRU(2*d, d, batch_first=True)
        self.out = nn.Sequential(nn.Linear(d, embedding.size(1)), nn.LayerNorm(embedding.size(1)))

    def write(self, ids):
        mask = ids.ne(self.pad)
        x = self.features[ids]
        key = F.normalize(self.keys(x), dim=-1)
        h = x
        for conv in self.mix:
            if self.ordered:
                y = conv(h.transpose(1, 2)).transpose(1, 2)
            else:
                # Same parameter count, but neighboring positions carry no order.
                avg = h.sum(1, keepdim=True) / mask.sum(1)[:, None, None].clamp_min(1)
                y = F.linear(h, conv.weight[:, :, 1], conv.bias)
                y = y + F.linear(avg, conv.weight[:, :, 0] + conv.weight[:, :, 2])
            h = (h + F.silu(y)) * mask[..., None]
        strength = self.salience(x).sigmoid() * mask[..., None]
        value = self.values(self.norm(h))
        if self.delta:
            return delta_write(key, value, strength)
        return (key * strength).transpose(1, 2) @ value

    def lookup(self, memory, ids):
        x = self.features[ids]
        key = F.normalize(self.keys(x), dim=-1)
        weights = self.query(x).squeeze(-1).masked_fill(ids.eq(self.pad), -torch.inf).softmax(1)
        cue = (weights[:, None] @ key)
        return self.read((cue @ memory).squeeze(1))

    def decode(self, context, ids):
        x = self.features[ids]
        h, _ = self.decoder(torch.cat((x, context[:, None].expand_as(x)), -1))
        return F.linear(self.out(h), self.words)

    @torch.no_grad()
    def generate(self, tok, memory, q, limit=12):
        context = self.lookup(memory, q)
        bos, eos, unk = [tok.token_to_id(s) for s in ("<bos>", "<eos>", "<unk>")]
        ids = torch.full((len(q), 1), bos, dtype=torch.long, device=q.device)
        for _ in range(limit):
            logits = self.decode(context, ids)[:, -1]
            logits[:, [self.pad, bos, unk]] = -torch.inf
            ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), 1)
            if ids.eq(eos).any(1).all():
                break
        return [tok.decode(a[:a.index(eos)] if eos in a else a).strip() for a in ids[:, 1:].tolist()]

def fit(cache, tok, data, args, seed, mode, *, start=None, delta=False):
    torch.manual_seed(seed)
    pad, bos = tok.token_to_id("<pad>"), tok.token_to_id("<bos>")
    model = Association(cache, pad, ordered=mode != "bag", delta=delta).to(data.passage.device)
    if start is not None:
        model.load_state_dict(start)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    groups = len(data.items)//4
    losses = []
    for _ in range(args.steps):
        # Four rows share their names, destinations and vocabulary.
        chunk = torch.randint(groups, (args.batch//4,), generator=rng)
        take = (4 * chunk[:, None] + torch.arange(4)).flatten().to(data.passage.device)
        x, q, y = data.passage[take], data.question[take], data.answer[take]
        opt.zero_grad(set_to_none=True)
        memory = model.write(x)
        context = model.lookup(memory, q)
        labels = y[:, :-1]
        decoder_ids = F.pad(labels, (1, 0), value=bos)
        scores = model.decode(context, decoder_ids)
        nll = F.cross_entropy(scores.transpose(1, 2), y, ignore_index=pad, reduction="none")
        loss = nll.sum() / y.ne(pad).sum()
        if mode == "contrast":
            # Swap the question on the SAME passage. Use the same teacher-forced
            # prefix for each comparison, stopping at the first differing token.
            paired = y.reshape(-1, 2, y.size(1)).flip(1).reshape_as(y)
            idx = (paired != y).long().argmax(1)
            row = torch.arange(len(idx), device=y.device)
            margin = scores[row, idx, y[row, idx]] - scores[row, idx, paired[row, idx]]
            loss = loss + .25 * F.softplus(-margin).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
    return model.eval(), float(torch.stack(losses[-10:]).mean())


def evaluate(tok, model, data, memory, condition):
    if condition == "empty":
        memory = torch.zeros_like(memory)
    elif condition == "swap":
        memory = memory.view(-1, 2, 2, *memory.shape[1:]).flip(1).reshape_as(memory)
    answers = model.generate(tok, memory, data.question)
    # Labels remain outside the inference path, including prompt construction.
    correct = [bool(_normalize(a)) and _normalize(a) == _normalize(q.answers[0])
               for a, q in zip(answers, data.items)]
    return dict(exact=sum(correct), questions=len(correct),
                both=sum(a and b for a, b in zip(correct[::2], correct[1::2])),
                changed=sum(a != b for a, b in zip(answers[::2], answers[1::2])),
                all_four=sum(all(correct[i:i+4]) for i in range(0, len(correct), 4))), answers


def run(args):
    torch.set_num_threads(3)
    base = json.loads(args.cache.with_suffix(".json").read_text())
    language = Path(base["source"])
    if hashlib.sha256((language/"report.json").read_bytes()).hexdigest() != base["source_digest"]:
        raise ValueError("Cache and overlay differ")
    sequence_seed = json.loads((language/"report.json").read_text())["seed"]
    tok = Tokenizer.from_file(str(language / "tokenizer.json"))
    cache = load_file(args.cache, device=args.device)
    data = {k: encoded(tok, v, args.device) for k, v in datasets(sequence_seed).items()}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in args.seeds:
        for mode in args.modes:
            start = time.perf_counter()
            model, loss = fit(cache, tok, data["train"], args, seed, mode)
            seconds = time.perf_counter()-start
            trial = dict(seed=seed, mode=mode, steps=args.steps, lr=args.lr, batch=args.batch,
                         train_examples=len(data["train"].items), seconds=seconds, loss=loss,
                         parameters=sum(p.numel() for p in model.parameters()), tests={})
            examples = {}
            with torch.no_grad():
                for name, test in data.items():
                    if name == "train":
                        continue
                    matrix = model.write(test.passage)
                    trial["tests"][name] = {}
                    for condition in ("own", "empty", "swap"):
                        scores, answers = evaluate(tok, model, test, matrix, condition)
                        trial["tests"][name][condition] = scores
                        if condition == "own":
                            examples[name] = [dict(passage=q.passage, question=q.question, answer=q.answers[0],
                                                   generated=a) for a, q in zip(answers, test.items)]
            label = f"{mode}-{seed}"
            save_file(model.state_dict(), output / (label+".safetensors"))
            (output / (label+".json")).write_text(json.dumps(examples, indent=2))
            results.append(trial)
            (output/"report.json").write_text(json.dumps(dict(cache=base, trials=results), indent=2, allow_nan=False))
            print(label, round(seconds, 2), round(loss, 4),
                  {k:(v["own"]["exact"],v["own"]["all_four"],v["swap"]["exact"])
                   for k, v in trial["tests"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--modes", choices=["bag", "ordered", "contrast"], nargs="+",
                   default=["bag", "ordered", "contrast"])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.output.exists() or args.batch < 4 or args.batch % 4 or args.steps < 1:
        p.error("Use a fresh path, a positive step count, and a batch divisible by four")
    run(args)
