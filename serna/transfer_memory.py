"""Experimental relation-aware fast weights. No test vocabulary in the training generator."""
import argparse
from collections import Counter
import hashlib
import random
import re
from pathlib import Path

from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from .span_memory import LIMIT, load_source
from .two_fact import CODE, KEY, from_file

HALF = KEY // 2
ROW = KEY + HALF + 1 + LIMIT * CODE
WIDTH = 14


def words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def signature(s):
    # Fixed content addresses for new words, independent of the batch's vocabulary.
    h = hashlib.shake_256(s.encode("ascii")).digest(HALF)
    return F.normalize(torch.tensor(list(h)).float() - 127.5, dim=0)


def spelling(s):
    s = "^^" + s
    return F.normalize(torch.stack([signature(":" + s[i:i+3]) for i in range(len(s)-2)]).sum(0), dim=0)


class Lexicon:
    """Ephemeral index for batching only. Output uses Serena's existing token codes."""
    def __init__(self, tok, codes, sentences):
        vocab = sorted({w for text in sentences for w in words(text)})
        self.index = {w:i+1 for i, w in enumerate(vocab)}
        self.entity = torch.stack([torch.zeros(HALF)] + [signature(w) for w in vocab])
        self.rel = torch.stack([torch.zeros(HALF)] + [spelling(w) for w in vocab])
        eos = tok.token_to_id("<eos>")
        ids = [[eos] * LIMIT]
        for x in tok.encode_batch([" " + w for w in vocab], add_special_tokens=False):
            if len(x.ids) >= LIMIT:
                raise ValueError("Word exceeds the decoder width")
            ids.append(x.ids + [eos]*(LIMIT-len(x.ids)))
        self.payload = codes.cpu()[torch.tensor(ids)]

    def encode(self, sentences):
        rows = [[self.index[w] for w in words(s)] for s in sentences]
        if any(not 1 <= len(row) <= WIDTH for row in rows):
            raise ValueError("Expected a short nonempty clause")
        return torch.tensor([row + [0]*(WIDTH-len(row)) for row in rows])


class RelationMemory(nn.Module):
    """Predict a source, relationship, destination and transferability from each utterance."""
    def __init__(self, original):
        super().__init__()
        for name in ("codes", "fallback", "scale"):
            self.register_buffer(name, getattr(original, name).detach().clone(), persistent=False)
        self.encoder = nn.Sequential(nn.Conv1d(HALF + 2*WIDTH, 48, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(48, 32, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(32, 6, 1))
        self.balance = nn.Parameter(torch.tensor(0.))
        self.threshold = nn.Parameter(torch.tensor(0.8))
        self.sharpness = nn.Parameter(torch.tensor(3.1))

    def roles(self, lex, ids):
        mask = ids.ne(0)
        pos = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
        end = (mask.sum(1, keepdim=True)-1-pos).clamp_min(0)
        identity = lex.entity
        if hasattr(self, "syntax"):
            # Rare words retain distinct memory addresses and decoder payloads,
            # but cannot identify themselves to the role or transfer classifier.
            frequent = [False] + [w in self.syntax for w in lex.index]
            identity = identity * identity.new_tensor(frequent)[:, None]
        x = torch.cat((identity[ids]*3, F.one_hot(pos, WIDTH).float(),
                       F.one_hot(end, WIDTH).float()), dim=-1)
        x = self.encoder((x * mask[..., None]).transpose(1, 2))
        weights = x[:, :5].masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        inherit = (x[:, 5]*mask).sum(1) / mask.sum(1)
        return weights, inherit

    def query(self, inputs):
        lex, ids = inputs
        w, _ = self.roles(lex, ids)
        return torch.cat(((w[:, 3:4] @ lex.entity[ids]).squeeze(1),
                          (w[:, 4:5] @ lex.rel[ids]).squeeze(1)), dim=-1)

    def write(self, lex, ids):
        n, m, _ = ids.shape
        ids = ids.flatten(0, 1)
        w, inherit = self.roles(lex, ids)
        head, tail = (w[:, [0, 2]] @ lex.entity[ids]).unbind(1)
        pred = (w[:, 1:2] @ lex.rel[ids]).squeeze(1)
        span = (w[:, 2:3] @ lex.payload[ids].flatten(2)).squeeze(1)
        return torch.cat((head, pred, tail, inherit.sigmoid()[:, None], span), dim=1).view(n, m, ROW)

    def match(self, subject, relation, transfer):
        # A transferable association can carry a requested predicate to the next read.
        predicate = torch.lerp(relation, torch.ones_like(relation), transfer)
        evidence = torch.lerp(subject, predicate, self.balance.sigmoid())
        return self.sharpness.exp().clamp(max=55.) * (evidence - self.threshold)

    def lookup(self, bank, cue, prior=None):
        head, pred, rest = bank.split((HALF, HALF, ROW-KEY), -1)
        source, verb = F.normalize(cue.reshape(len(bank), -1, 2, HALF), dim=-1).unbind(-2)
        sub = source @ F.normalize(head, dim=-1).transpose(1, 2)
        rel = verb @ F.normalize(pred, dim=-1).transpose(1, 2)
        scores = self.match(sub, rel, rest[:, None, :, HALF])
        activity = scores.softmax(-1)
        confidence = (activity * scores).sum(-1).sigmoid().flatten()
        if prior is not None:
            confidence = confidence * prior
        value = activity @ rest
        dest, transferable, payload = value.split((HALF, 1, LIMIT*CODE), dim=-1)
        next_source = torch.lerp(source, dest, transferable)
        address = torch.cat((next_source, verb), dim=-1).reshape(-1, KEY)
        return address, payload.reshape(-1, LIMIT, CODE), confidence

    def logits(self, state):
        _, span, conf = state
        vectors = torch.lerp(F.normalize(self.fallback, dim=1), span, conf[:, None, None])
        return vectors @ self.codes.T * self.scale.exp().clamp(max=40.)


def training_examples(seed, n=1800):
    """Role supervision only on a synthetic agent/delegation game."""
    rng = random.Random(seed)
    stems = ("gather", "request", "fetch", "order", "paint", "collect", "pick", "pack",
             "receive", "sing", "return", "play", "lift", "move", "deliver", "wear")
    fictional = ["".join(rng.choices("abcdefghijklmnpqrstuvxyz", k=rng.randrange(4, 8))) for _ in range(600)]
    rows = []
    for _ in range(n):
        a, b = rng.sample(fictional, 2)
        verb = rng.choice(stems)
        start = rng.choice(["a ", "the ", ""])
        action = rng.choice(["is represented by", "is run by", "is a delegate of",
                             "is a copy of", "is operated by", "is a proxy for", "uses"])
        irrelevant = rng.choice(["stands beside", "is close to", "sits behind", "is distant from",
                                 "is watching", "is facing", "is a rival of", "meets"])
        for phrase, inherit in ((action, 1), (irrelevant, 0), (verb+"s", 0)):
            text = start + a + " " + phrase + " " + b
            tokens = words(text)
            rows.append((text, [tokens.index(a), len(tokens)-2, len(tokens)-1, -1, -1], inherit))
        q = "what does " + start + a + " " + verb
        rows.append((q, [-1, -1, -1, words(q).index(a), len(words(q))-1], -1))
    return rows


def train(net, tok, seed, steps):
    rows = training_examples(seed)
    texts, labels, types = zip(*rows)
    lex = Lexicon(tok, net.codes, texts)
    x, labels, types = lex.encode(texts), torch.tensor(labels), torch.tensor(types)
    opt = torch.optim.AdamW(net.parameters(), lr=.005)
    for i in range(steps):
        idx = torch.randint(len(x), (96,))
        role, inherit = net.roles(lex, x[idx])
        loss = F.nll_loss(role.clamp_min(1.e-9).log().flatten(0, 1), labels[idx].flatten(), ignore_index=-1)
        valid = types[idx].ge(0)
        loss = loss + F.binary_cross_entropy_with_logits(inherit[valid], types[idx][valid].float())
        # Calibrate approximate matching on independent synthetic pairs only.
        subject, relation, link = torch.randint(2, (3, 96)).float()
        observed_sub = subject + .1*(1-subject)*torch.randn(96)
        observed_rel = relation * (.75+.25*torch.rand(96)) + (1-relation) * .17*torch.randn(96)
        logits = net.match(observed_sub, observed_rel, link)
        valid_match = subject * torch.maximum(relation, link)
        loss += F.binary_cross_entropy_with_logits(logits, valid_match)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i in (0, steps//2, steps-1):
            print(seed, i+1, "loss", round(loss.item(), 5), flush=True)


def fresh(args, seed):
    torch.manual_seed(seed)
    cache, tok = load_source(args.cache, "cpu")
    original = from_file(cache, tok, args.adaptive / f"mixed-{seed}.safetensors", "cpu")
    net = RelationMemory(original)
    if getattr(args, "blind", False):
        counts = Counter(w for s, _, _ in training_examples(seed) for w in words(s))
        net.syntax = frozenset(w for w, n in counts.items() if n >= 100)
    return net, tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "adaptive", "store"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.store.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        target = args.store / f"relations-{seed}.safetensors"
        if target.exists():
            raise FileExistsError(target)
        net, tok = fresh(args, seed)
        train(net, tok, seed, args.steps)
        save_file(net.state_dict(), target)
        print("saved", target, "parameters", sum(p.numel() for p in net.parameters()))


if __name__ == "__main__":
    main()
