"""Fit a short-term lexical readout on frozen regional token weights."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .lexical_recall import Lexicon, LexicalRecall, marginal_loss, PIECES
from .recall_curriculum import sample
from .recall_variation import extra
from .receptive_data import pair
from .verified_regional import checkpoint_tokenizer


def lessons(count, seed, varied=False):
    rng = random.Random(seed)
    for i in range(count):
        if i % 5 == 4:
            item = pair("train",i//10,seed)[(i//5)%2]
            yield (*item.facts,item.question),item.answer
        else:
            turns,answer = extra(rng) if varied and rng.random()<.6 else sample(rng)
            if len(turns)>1 and rng.random()<.08:
                turns,answer = turns[:-1],None
            yield turns,answer


def batches(lex, data, directory):
    frames, labels = [], []
    with (directory/"lessons.jsonl").open("x",encoding="utf8") as f:
        for turns, answer in data:
            frame = lex.frame(turns)
            target = lex.encode(answer) if answer is not None else (0,)*PIECES
            if answer is not None and (not target[0] or not any(r[1:]==target for r in frame)):
                raise ValueError("Unobservable training target")
            frames.append(frame)
            labels.append(target)
            f.write(json.dumps([turns,answer])+"\n")
    return torch.tensor(frames),torch.tensor(labels)


def run(args):
    start = monotonic()
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    manifest = json.loads((args.base/"base.json").read_text())
    tok = checkpoint_tokenizer(args.base)
    lex = Lexicon(tok,tok.get_vocab_size())
    index = json.loads((args.base/"model.safetensors.index.json").read_text())
    shard = args.base/index["weight_map"]["tokens.weight"]
    if hashlib.sha256(shard.read_bytes()).hexdigest()!=manifest["files"][shard.name]:
        raise ValueError("Unexpected parent embedding shard")
    with safe_open(shard,framework="pt") as f:
        table = f.get_slice("tokens.weight")[:lex.vocab].float().to(args.device)
    model = LexicalRecall(table.size(1)).to(args.device)
    plan = dict(parent=manifest["identity"],seed=args.seed,steps=args.steps,count=args.count,
                parameters=sum(p.numel() for p in model.parameters()),vocabulary=lex.vocab,varied=args.varied)
    print(plan,flush=True)
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    frames, labels = (x.to(args.device) for x in batches(lex,lessons(args.count,args.seed,args.varied),out))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=.0003)
    losses = []
    for step in range(1,args.steps+1):
        batch = torch.randint(len(frames),(64,),device=args.device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(table,frames[batch])
        loss = marginal_loss(logits,frames[batch],labels[batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
        if step%200==0 or step==args.steps:
            print(dict(step=step,loss=torch.stack(losses).mean().item(),
                       elapsed=monotonic()-start),flush=True)
            losses.clear()
    save_file(model.cpu().state_dict(),out/"recall.safetensors",
              metadata={"parent":manifest["identity"],"format":"lexical-recall-1"})
    print("saved",out,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=24117)
    cli.add_argument("--count",type=int,default=32000)
    cli.add_argument("--steps",type=int,default=1800)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--varied",action="store_true")
    run(cli.parse_args())
