"""A shared fast-weight network for linked observations. No role-specific address slots."""
import argparse
import json
from pathlib import Path
import time

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .span_memory import LIMIT, decode, load_source, pack
from .reading import _normalize
from .two_fact_data import episodes

KEY, CODE = 128, 64
ROW = 2*KEY + LIMIT*CODE


def texts(rows, field):
    return [s for r in rows for s in getattr(r, field)]


def encode(tok, strings, device):
    return pack(tok, [" " + s for s in strings], device)


def targets(tok, strings, device):
    eos, pad = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
    labels = [row.ids+[eos] for row in tok.encode_batch([" "+s for s in strings], add_special_tokens=False)]
    if any(len(y) > LIMIT for y in labels):
        raise ValueError("Answer exceeds available token slots")
    return torch.tensor([row+[pad]*(LIMIT-len(row)) for row in labels], device=device)


class FactNetwork(nn.Module):
    """Each event produces one neuron in a temporary key/value network.

    No attention position encodings or type tags across events. A second read
    has access to the entire same set of neurons, including unrelated facts.
    """
    def __init__(self, cache, tok):
        super().__init__()
        self.eos, self.pad = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
        table = F.linear(cache["embedding"].float(), cache["observe_projection.weight"][:80].float())
        table = F.layer_norm(table, (80,))
        table[self.pad] = 0.
        self.register_buffer("features", table, persistent=False)
        rng = torch.Generator().manual_seed(305)
        for name, size in (("identity", KEY), ("codes", CODE)):
            fixed = F.normalize(torch.randn(len(table), size, generator=rng), dim=-1)
            self.register_buffer(name, fixed, persistent=False)
        self.encoder = nn.Sequential(nn.Conv1d(80, 80, 5, padding=2), nn.SiLU(),
                                     nn.Conv1d(80, 64, 3, padding=1), nn.SiLU(), nn.Conv1d(64, 5, 1))
        self.fallback = nn.Parameter(torch.randn(LIMIT, CODE)*.05)
        self.cutoff = nn.Parameter(torch.tensor(.48))
        self.scale = nn.Parameter(torch.tensor(2.6))

    def local(self, ids):
        x = self.features[ids].transpose(1, 2)
        return self.encoder(F.pad(x, (0, 1))).transpose(1, 2)[:, :ids.shape[1]]

    def address(self, ids, raw):
        weights = raw.sigmoid() * ids.ne(self.pad)
        return F.normalize((weights[:, None] @ self.identity[ids]).squeeze(1), dim=-1)

    def query(self, ids):
        return self.address(ids, self.local(ids)[..., 0])

    def write(self, events):
        """Input B x events x tokens. Every fact is written independently."""
        b, n, _ = events.shape
        ids = events.flatten(0, 1)
        x = self.local(ids)
        k = self.address(ids, x[..., 1])
        link = self.address(ids, x[..., 2])
        mask = ids.eq(self.pad)
        start = x[..., 3].masked_fill(mask, -torch.inf).softmax(-1)
        end = x[..., 4].sigmoid().masked_fill(mask, 1.)
        z = torch.lerp(self.codes[ids], self.codes[self.eos], end[..., None])
        z = torch.cat((z, self.codes[self.eos].expand(len(z), LIMIT-1, -1)), 1)
        span = torch.einsum("bt,btwl->blw", start, z.unfold(1, LIMIT, 1))
        return torch.cat((k, link, span.flatten(1)), dim=1).reshape(b, n, ROW)

    def lookup(self, bank, cue, prior=None):
        if bank.ndim != 3 or bank.size(2) != ROW or len(cue) % len(bank):
            raise ValueError("Expected one network per group of queries")
        weights_in, weights_out = bank.split((KEY, ROW-KEY), -1)
        indexed = F.normalize(cue, dim=-1).reshape(len(bank), -1, KEY)
        match = indexed @ weights_in.transpose(1, 2)
        activity = (match*16.).softmax(-1)
        quality = (activity * match).sum(-1).flatten()
        value = (activity @ weights_out).flatten(0, 1)
        conf = (15.*(quality-self.cutoff)).sigmoid()
        if prior is not None:
            conf = conf * prior
        next_key = value[:, :KEY]
        payload = value[:, KEY:].view(-1, LIMIT, CODE)
        return next_key, payload, conf

    def logits(self, state):
        _, span, conf = state
        representation = torch.lerp(F.normalize(self.fallback, dim=1), span, conf[:, None, None])
        return (representation @ self.codes.T) * self.scale.exp().clamp(max=40.)

    def read(self, bank, queries):
        first = self.lookup(bank, self.query(queries))
        second = self.lookup(bank, first[0], first[2])
        return self.logits(first), self.logits(second)


def build_training(tok, device, count=1800):
    items = episodes(count, 91012)
    events = [s for row in items for s in row.ownership+row.parking]
    x = encode(tok, events, device).view(count, 6, -1)
    q = encode(tok, texts(items, "questions"), device).view(count, 4, -1)
    gold = [targets(tok, texts(items, k), device).view(count, 4, LIMIT) for k in ("links", "answers")]
    return x, q, *gold


def fit(net, data, seed, steps, auxiliary):
    x, q, links, answers = data
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    history = []
    for step in range(steps):
        idx = torch.randint(len(x), (24,), generator=rng).to(x.device)
        net.train()
        opt.zero_grad(set_to_none=True)
        memory = net.write(x[idx])
        a, b = net.read(memory, q[idx].flatten(0, 1))
        loss = F.cross_entropy(b.flatten(0, 1), answers[idx].flatten(), ignore_index=net.pad)
        if auxiliary:
            loss = loss + .4*F.cross_entropy(a.flatten(0, 1), links[idx].flatten(), ignore_index=net.pad)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step+1 == steps:
            history.append(round(float(loss.detach()), 4))
    return history


def correct(predictions, gold):
    return [bool(_normalize(g)) and _normalize(g) == _normalize(y)
            for g, y in zip(predictions, gold, strict=True)]


def score(guesses, truth):
    hits = correct(guesses, truth)
    yes = [v for v, t in zip(hits, truth) if t != "unknown"]
    return dict(n=len(hits), exact=sum(hits), complete=sum(all(hits[i:i+4]) for i in range(0,len(hits),4)),
                positive=sum(yes), positives=len(yes), absent=sum(hits)-sum(yes))


def from_file(cache, tok, path, device):
    net = FactNetwork(cache, tok).to(device)
    net.load_state_dict(load_file(path, device=str(device)))
    return net.eval().requires_grad_(False)


@torch.no_grad()
def dev(net, tok, device):
    items = episodes(40, 1123, split="standard")
    bank = net.write(encode(tok,[s for row in items for s in row.ownership+row.parking],device).view(len(items),6,-1))
    a, b = net.read(bank, encode(tok, texts(items, "questions"), device))
    return [score(decode(tok, logits), texts(items, field)) for logits, field in ((a,"links"), (b,"answers"))]


def run(args):
    torch.set_num_threads(3)
    cache, tok = load_source(args.cache, args.device)
    data = build_training(tok, args.device)
    print([x.shape for x in data], flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    trials = []
    for seed in args.seeds:
        for mode in args.modes:
            torch.manual_seed(seed)
            net = FactNetwork(cache, tok).to(args.device)
            t = time.perf_counter()
            history = fit(net, data, seed, args.steps, mode == "joint")
            elapsed = time.perf_counter()-t
            stats = dev(net.eval(), tok, args.device)
            save_file(net.state_dict(), args.output / f"{mode}-{seed}.safetensors")
            print(mode, seed, round(elapsed, 2), history, stats, flush=True)
            trials.append(dict(mode=mode, seed=seed, steps=args.steps, seconds=elapsed, loss=history,
                               parameters=sum(p.numel() for p in net.parameters()), dev=stats))
            (args.output/"report.json").write_text(json.dumps(trials, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--seeds", type=int, nargs="+", default=[7,19,41])
    p.add_argument("--modes", choices=["final","joint"], nargs="+", default=["joint", "final"])
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    args=p.parse_args()
    if args.steps < 1:
        p.error("Need at least one update")
    run(args)
