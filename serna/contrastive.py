"""Prediction trials on frozen Serena states. No access to labels at inference."""
import argparse
import json
from pathlib import Path
import time

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F


def ordered_features(z, valid, lags=7):
    """Unigram and directional skip-pair features. Positions never cross a row."""
    z = z * valid[..., None]
    out = z.sum(1)
    for lag in range(1, min(lags + 1, z.size(1))):
        before = z[:, :-lag].roll(11 * lag, dims=-1)
        out = out + 0.30 * (z[:, lag:] * before.tanh()).sum(1)
    return out / valid.sum(1, keepdim=True).clamp_min(1)


class FrozenTarget(nn.Module):
    """Keep the codebook fixed and remove the common direction using training data."""
    def __init__(self, table, center, lags=7):
        super().__init__()
        self.register_buffer("table", table.detach().clone())
        self.register_buffer("center", center.detach().clone())
        self.lags = lags

    @classmethod
    def fit(cls, embedding, projection, training, lags=7):
        # Drop the common speech embedding and projection bias. No row from
        # validation enters the target transform or vocabulary statistics.
        table = F.linear(embedding.float(), projection.float())
        table = F.layer_norm(table, table.shape[-1:])
        raw = [ordered_features(table[x], torch.ones_like(x, dtype=torch.bool), lags)
               for x in training.split(128)]
        return cls(table, torch.cat(raw).mean(0), lags)

    def forward(self, ids, valid=None):
        if valid is None:
            valid = torch.ones_like(ids, dtype=torch.bool)
        return F.normalize(ordered_features(self.table[ids], valid, self.lags) - self.center, dim=-1)


def pair_loss(predicted, actual, late, temperature=0.12):
    """Other documents in the same domain and a later chunk from this document."""
    p = F.normalize(predicted.float(), dim=-1)
    with torch.autocast(p.device.type, enabled=False):
        scores = p @ actual.detach().float().T
        delayed = (p * late.detach().float()).sum(-1, keepdim=True)
        labels = torch.arange(len(p), device=p.device)
        # Reverse matching discourages a single universally popular target.
        return (F.cross_entropy(torch.cat((scores, delayed), 1) / temperature, labels)
                + F.cross_entropy(scores.T / temperature, labels)) * 0.5


def diagnostics(p, actual, late):
    """Top one of eight, matched-minus-shuffled and adjacent vs delayed."""
    p = F.normalize(p.float(), dim=1)
    n, d = p.shape
    scores = torch.bmm(p.view(-1, 8, d), actual.view(-1, 8, d).transpose(1, 2))
    correct = scores.diagonal(dim1=1, dim2=2)
    ties = scores == scores.amax(2, keepdim=True)
    credit = (ties.float() / ties.sum(2, keepdim=True)).diagonal(dim1=1, dim2=2)
    own = correct.flatten()
    other = (scores.sum(2).flatten() - own) / 7
    margin = (own - other).view(-1, 8).mean(1)
    delay = own - (p * late).sum(1)
    return dict(n=n, top1=float(credit.mean()), matched=float(own.mean()), gap=float(margin.mean()),
                near_win=float(((delay > 1e-6).float() + 0.5 * (delay.abs() <= 1e-6)).mean()),
                group_gaps=margin.tolist())


class Probe(nn.Module):
    """Small learned readout of frozen, causal event features."""
    def __init__(self, width, latent):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, latent))

    def forward(self, x):
        return self.network(x)


def source(cache, split, view):
    tensors = [cache[split+"."+key] for key in view.split("+")]
    # Scale each view using training rows only. Clip standard deviations near zero.
    scaled = []
    for key, tensor in zip(view.split("+"), tensors):
        train = cache["train."+key]
        scaled.append((tensor - train.mean(0)) / train.std(0).clamp_min(1e-4))
    return torch.cat(scaled, 1).clamp(-6, 6)


def encode(target, ids):
    return tuple(torch.cat([target(x) for x in part.split(128)]) for part in ids.split(64, 1))


def lexical(training, test, vocab):
    """Cosine overlap of token counts with train-only inverse document frequency."""
    def counts(ids):
        table = torch.zeros(len(ids), vocab, device=ids.device)
        return table.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float))
    freq = (counts(training) > 0).sum(0)
    idf = torch.log((1 + len(training)) / (1 + freq)) + 1
    vectors = [F.normalize(counts(x) * idf, dim=1) for x in test.split(64, 1)]
    return score(vectors[0], vectors)


def score(p, vectors):
    return {name: diagnostics(q, a, d) for name, q, a, d in
            zip(("dialogue", "stories"), p.chunk(2), vectors[1].chunk(2), vectors[2].chunk(2))}


def schedule(n, batch, steps, seed):
    # Same batch order for every treatment within one seed. Source alternates.
    if not 0 < batch <= n or steps < 1:
        raise ValueError("Need positive steps and a full batch per domain")
    rng = torch.Generator().manual_seed(seed)
    blocks = []
    while len(blocks) < steps:
        left = torch.randperm(n, generator=rng).split(batch)
        right = (n + torch.randperm(n, generator=rng)).split(batch)
        for a, b in zip(left, right):
            if len(a) == batch:
                blocks.extend((a, b))
    return blocks[:steps]


def train(x, vectors, seed, batches, mode, permutation=False):
    torch.manual_seed(seed)
    net = Probe(x.size(1), vectors[1].size(1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    _, gold, late = vectors
    if permutation:
        gold, late = (torch.cat([v.roll(1, 0) for v in z.chunk(2)]) for z in (gold, late))
    costs = []
    for ids in batches:
        ids = ids.to(x.device)
        opt.zero_grad(set_to_none=True)
        p = net(x[ids])
        if mode == "cosine":
            loss = (1 - F.cosine_similarity(p, gold[ids])).mean()
        else:
            loss = pair_loss(p, gold[ids], late[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        costs.append(loss.detach())
    return net.eval(), float(torch.stack(costs[-10:]).mean())

@torch.no_grad()
def collision_audit(cache, target, language):
    from collections import Counter
    from tokenizers import Tokenizer
    from .reading import paired_curriculum

    tokenizer = Tokenizer.from_file(str(language / "tokenizer.json"))
    seed = json.loads((language / "report.json").read_text())["seed"]
    train_rows, test_rows = paired_curriculum(seed)
    results = {}
    for name, questions in (("train", train_rows), ("held", test_rows)):
        matched = [0, 0, 0]
        examples = [[tokenizer.token_to_id("<bos>")] + tokenizer.encode(q.prompt, add_special_tokens=False).ids
                    for q in questions]
        for left, right in zip(examples[::2], examples[1::2]):
            def pairs(row, lag):
                return Counter(zip(row, row[lag:]))
            for i, lags in enumerate(((0,), (0, 1), (0, 1, 2, 4))):
                matched[i] += int(all(pairs(left, lag) == pairs(right, lag) for lag in lags))
        results[name] = dict(pairs=len(questions)//2, unigram=matched[0], adjacent=matched[1],
                             including_2_and_4=matched[2])
        if name == "held":
            masks = [torch.tensor(row) for row in examples]
            x = nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=-1).to(target.table.device)
            valid = x >= 0
            h = cache["embedding"][x.clamp_min(0)] * valid[..., None]
            pooled = h.sum(1) / valid.sum(1, keepdim=True) + cache["event"]
            old = F.linear(pooled, cache["observation_latent.weight"], cache["observation_latent.bias"])
            for key, z in (("old", old), ("new", target(x.clamp_min(0), valid))):
                distances = 1 - F.cosine_similarity(z[::2], z[1::2])
                results[name][key] = dict(min=float(distances.min()), median=float(distances.median()),
                                          distinct=int((distances > 1e-5).sum()))
    return results


def run(args):
    torch.set_num_threads(3)
    started = time.perf_counter()
    metadata = json.loads(args.cache.with_suffix(".json").read_text())
    cache = load_file(args.cache, device=args.device)
    train_ids, test_ids = cache["train.ids"], cache["test.ids"]
    if len(train_ids) % 2 or len(test_ids) % 16 or len(train_ids)//2 < args.batch:
        raise ValueError("Test groups need eight rows each and train groups need one full batch")
    target = FrozenTarget.fit(cache["embedding"], cache["observation_latent.weight"], train_ids[:, 64:128])
    tr, te = encode(target, train_ids), encode(target, test_ids)
    results = dict(cache=metadata, steps=args.steps, batch=args.batch, trials=[],
                   lexical=lexical(train_ids, test_ids, len(cache["embedding"])),
                   repeat=score(te[0], te), fixed=score(torch.ones_like(te[0]), te),
                   collisions=collision_audit(cache, target, Path(metadata["source"])))
    print("Collisions", results["collisions"], flush=True)
    print("Repeat", [v["top1"] for v in results["repeat"].values()], flush=True)
    for seed in args.seeds:
        batches = schedule(len(train_ids)//2, args.batch, args.steps, seed)
        for view, mode, corrupt in (
                ("hidden", "cosine", False), ("hidden", "contrast", False),
                ("sub", "contrast", False), ("mean", "contrast", False),
                ("mean+sub", "cosine", False), ("mean+sub", "contrast", False),
                ("mean+sub", "contrast", True)):
            net, loss = train(source(cache, "train", view), tr, seed, batches, mode, corrupt)
            with torch.no_grad():
                pred = net(source(cache, "test", view))
                result = score(pred, te)
            results["trials"].append(dict(seed=seed, view=view, mode=mode, shuffled=corrupt,
                                          loss=loss, scores=result))
            print(seed, view, mode, corrupt, [(round(row["top1"], 3), round(row["gap"], 3))
                                               for row in result.values()], flush=True)
    results["seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 41])
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    if args.output.exists() or args.steps < 1 or args.batch < 2:
        p.error("Choose a new output, a positive step count and a batch size >=2")
    run(args)
