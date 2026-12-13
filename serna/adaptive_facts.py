"""Learn when a second read pays off, holding question wording fixed."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .memory_challenge import BLIND_NAMES, REAL_PLACES, NONCE_PLACES
from .span_memory import LIMIT, decode, load_source
from .two_fact import FactNetwork, KEY, correct, encode, score, targets, texts, from_file
from .two_fact_data import COLORS, TRAIN_NAMES, TRAIN_PLACES
from .two_fact_loop import LinkedRecall, frozen_parts, final_logits


@dataclass(frozen=True)
class Mixed:
    facts: tuple
    questions: tuple
    answers: tuple
    first: tuple
    kinds: tuple


def mixed(count, seed, split="train", *, invert=False):
    """Direct and linked facts share the same memory and identical questions."""
    rng = random.Random(seed)
    names = TRAIN_NAMES if split=="train" else BLIND_NAMES
    places = TRAIN_PLACES if split=="train" else NONCE_PLACES if split=="nonce" else REAL_PLACES
    result = []
    for _ in range(count):
        a, b, c, d = colors = rng.sample(COLORS, 4)
        people = rng.sample(names, 3)
        sites = rng.sample(places, 6)
        direct = set(rng.sample(range(3), rng.choice((1, 2))))
        if invert:
            direct = set(range(3))-direct
        facts, first, answers, labels = [], {}, {}, {}
        for i, person in enumerate(people):
            color = colors[i]
            loc = sites[i]
            if i in direct:
                # The unused person supplies an unrelated distractor, never a
                # second copy of the direct destination.
                facts.append(f"The {color} car is parked at the {loc}.")
                other = sites[i+3]
                first[color] = loc
                labels[color] = "direct"
            else:
                facts.append(f"{person} owns the {color} car.")
                other = loc
                first[color] = person
                labels[color] = "linked"
            answers[color] = loc
            facts.append(f"{person} parked their car at the {other}.")
        rng.shuffle(facts)
        rng.shuffle(colors)
        result.append(Mixed(tuple(facts), tuple(f"Where is the {c} car?" for c in colors),
                            tuple(answers.get(c, "unknown") for c in colors),
                            tuple(first.get(c, "unknown") for c in colors),
                            tuple(labels.get(c, "absent") for c in colors)))
    return result


def train_mixed(net, tok, device, seed, steps=144):
    rows = mixed(1200, 38417)
    x = encode(tok, texts(rows, "facts"), device).reshape(len(rows),6,-1)
    q = encode(tok, texts(rows, "questions"), device).reshape(len(rows),4,-1)
    y = targets(tok, texts(rows, "answers"), device).reshape(len(rows),4,LIMIT)
    interim = targets(tok, texts(rows, "first"), device).reshape_as(y)
    net.train().requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        take = torch.randint(len(rows), (24,), generator=rng).to(device)
        opt.zero_grad(set_to_none=True)
        pred1, pred2 = net.read(net.write(x[take]), q[take].flatten(0,1))
        loss1 = F.cross_entropy(pred1.flatten(0,1), interim[take].flatten(), ignore_index=net.pad)
        # Learn the second retrieval on linked examples. A direct example
        # should already have its destination after the first lookup.
        mask = (y[take] != interim[take]).any(-1)
        second = y[take].masked_fill(~mask[...,None], net.pad)
        loss2 = F.cross_entropy(pred2.flatten(0,1), second.flatten(), ignore_index=net.pad)
        (loss1+loss2).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return net.eval().requires_grad_(False)


class HaltAdapter(nn.Module):
    """Estimate the value of another read from the current confidence and address overlap."""
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(2,12), nn.SiLU(), nn.Linear(12,1))

    def forward(self, evidence):
        return self.head(evidence).squeeze(-1)


class AdaptiveRecall(LinkedRecall):
    def __init__(self, *args, adapter=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter = adapter
        self.training_inputs = None

    @torch.no_grad()
    def amend(self, decision, draft, valid, iteration):
        i, pos = self.indices(draft, valid)
        if iteration:
            return decision
        x = draft[i, pos].float()
        cue = F.normalize(x[:, self.address], dim=1)
        trust = (.5+x[:, self.certainty]/12).clamp(0,1)
        # Only the addressing weights are inspected. No values from the next
        # lookup, question types, or gold answers can reach this decision.
        keys = self.bank[:, :, :KEY]
        maximum = (cue.reshape(len(keys), -1, KEY) @ keys.transpose(1,2)).amax(-1).flatten()
        evidence = torch.stack((maximum, trust), dim=-1)
        if getattr(self.adapter, "include_address", False):
            evidence = torch.cat((evidence, cue), dim=1)
        self.training_inputs = (evidence, decision[i, pos])
        result = decision.clone()
        if self.adapter is not None:
            result[i, pos] = decision[i, pos] + self.adapter(evidence)
        return result


@torch.no_grad()
def run_batch(parts, net, bank, words, adapter=None):
    _, tok, index, raw, table, loop, bridge = parts
    ids = torch.tensor([index[s] for s in words], device=table.device).repeat_interleave(LIMIT)
    initial, mask = raw["initial"][ids], raw["valid"][ids]
    hook = AdaptiveRecall(net, bank, encode(tok, words, table.device), bridge, table, adapter=adapter)
    first = hook.before(initial, mask)
    i, pos = hook.indices(first, mask)
    selected, trace = loop(first, mask, max_revisions=1, after_revision=hook.revise,
                           amend_decision=hook.amend, force=adapter is None)
    initial_words = decode(tok, final_logits(first, mask, table))
    output = decode(tok, final_logits(selected, mask, table))
    return initial_words, output, hook.training_inputs, trace.depth[i,pos].reshape(-1,LIMIT).float().mean(1)


def fit_adapter(parts, net, seed):
    """Supervise gate from complete decoded outcomes on separate training episodes."""
    _, tok, _, _, table, _, _ = parts
    rows = mixed(80, 7812)
    evidence, default, outcomes = [], [], []
    for i in range(0,len(rows),4):
        group = rows[i:i+4]
        x = encode(tok, texts(group,"facts"),table.device).view(len(group),6,-1)
        before, after, (feat, native), _ = run_batch(parts, net, net.write(x), texts(group, "questions"))
        gold = texts(group,"answers")
        gain = [b and not a for a,b in zip(correct(before,gold),correct(after,gold))]
        evidence.append(feat)
        default.append(native)
        outcomes.extend(gain)
    torch.manual_seed(seed)
    head = HaltAdapter().to(table.device)
    opt = torch.optim.AdamW(head.parameters(), lr=.05)
    x, base = torch.cat(evidence), torch.cat(default)
    y = torch.tensor(outcomes, dtype=torch.float, device=x.device).repeat_interleave(LIMIT)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(x)+base,y)
        loss.backward()
        opt.step()
    return head.eval().requires_grad_(False)


@torch.no_grad()
def audit(parts, net, head, bank, rows):
    arms = {"one":[], "two":[], "adaptive":[]}
    depth = []
    for i in range(0,len(rows),4):
        q = texts(rows[i:i+4],"questions")
        x = bank[i:i+4]
        first, forced, _, _ = run_batch(parts, net, x, q)
        _, auto, _, d = run_batch(parts, net, x, q, head)
        arms["one"].extend(first)
        arms["two"].extend(forced)
        arms["adaptive"].extend(auto)
        depth.extend(d.tolist())
    gold, kinds = texts(rows,"answers"), texts(rows,"kinds")
    result = {}
    for tag, guesses in arms.items():
        hits = correct(guesses,gold)
        counts = {kind:sum(ok for ok,k in zip(hits,kinds) if k==kind) for kind in set(kinds)}
        result[tag] = dict(**score(guesses,gold), by_type=counts, guesses=guesses)
    result["revision"] = {kind:[sum(d for d,k in zip(depth,kinds) if k==kind),kinds.count(kind)]
                          for kind in set(kinds)}
    return result


def run(args):
    from .two_fact_audit import cases
    torch.set_num_threads(3)
    parts = frozen_parts(args)
    cache, tok = parts[:2]
    args.output.mkdir(parents=True,exist_ok=False)
    results = {}
    for seed in args.seeds:
        net = from_file(cache,tok,args.models/f"joint-{seed}.safetensors",args.device)
        train_mixed(net,tok,args.device,seed)
        head = fit_adapter(parts,net,seed)
        save_file(net.state_dict(),args.output/f"mixed-{seed}.safetensors")
        save_file(head.state_dict(),args.output/f"gate-{seed}.safetensors")
        results[seed] = {}
        for name in ("standard","invert","nonce","linked"):
            if name=="linked":
                panel = cases()["standard"]
                rows = [Mixed(r.ownership+r.parking,r.questions,r.answers,r.links,
                              tuple("linked" if a!="unknown" else "absent" for a in r.answers)) for r in panel]
            else:
                rows = mixed(64,45194,name,invert=name=="invert")
            x = encode(tok,texts(rows,"facts"),args.device).view(len(rows),6,-1)
            result = audit(parts,net,head,net.write(x),rows)
            results[seed][name] = result
            print(seed,name,[result[k]["exact"] for k in ("one","two","adaptive")],
                  result["adaptive"]["complete"], result["revision"],flush=True)
        (args.output/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("cache","drafts","bridge","models","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--seeds",type=int,nargs="+",default=[7,19,41])
    run(p.parse_args())
