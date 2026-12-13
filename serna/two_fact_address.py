"""Check if an intermediate address should trigger a read even when the next fact is missing."""
import argparse
import json
from pathlib import Path

from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_facts import AdaptiveRecall, Mixed, audit, mixed
from .two_fact import KEY, correct, encode, from_file, texts
from .two_fact_loop import frozen_parts, final_logits
from .span_memory import LIMIT, decode
from .two_fact_stress import stress_cases


class AddressGate(nn.Module):
    include_address = True
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(2+KEY,24), nn.SiLU(), nn.Linear(24,1))

    def forward(self, evidence):
        return self.head(evidence).squeeze(-1)


def incomplete(rows):
    """Leave direct statements intact and remove the three people-parking facts."""
    result = []
    for row in rows:
        facts = tuple(s for s in row.facts if " parked their car " not in s)
        y = tuple(a if kind=="direct" else "unknown" for a,kind in zip(row.answers,row.kinds))
        if len(facts)!=3:
            raise ValueError("Expected three remaining facts")
        result.append(Mixed(facts,row.questions,y,row.first,row.kinds))
    return result


@torch.no_grad()
def outcome_batch(parts, net, head, rows):
    _,tok,index,raw,table,loop,bridge = parts
    words = texts(rows, "questions")
    ids = torch.tensor([index[q] for q in words],device=table.device).repeat_interleave(LIMIT)
    x,mask = raw["initial"][ids],raw["valid"][ids]
    inputs = encode(tok,texts(rows,"facts"),table.device)
    bank = net.write(inputs.view(len(rows),len(rows[0].facts),-1))
    hooks = AdaptiveRecall(net,bank,encode(tok,words,table.device),bridge,table,adapter=head)
    start = hooks.before(x,mask)
    output,_ = loop(start,mask,max_revisions=1,after_revision=hooks.revise,
                    amend_decision=hooks.amend,force=True)
    before = decode(tok,final_logits(start,mask,table))
    after = decode(tok,final_logits(output,mask,table))
    truth = texts(rows,"answers")
    y = [b and not a for a,b in zip(correct(before,truth),correct(after,truth))]
    return (*hooks.training_inputs, torch.tensor(y,device=table.device).float().repeat_interleave(LIMIT))


def train(parts,net,seed):
    torch.manual_seed(seed)
    head = AddressGate().to(parts[4].device)
    rows = mixed(160,99971)
    data = rows + incomplete(rows)
    batches = [outcome_batch(parts,net,head,data[i:i+8]) for i in range(0,len(data),8)]
    x,base,y = (torch.cat(k) for k in zip(*batches))
    opt = torch.optim.AdamW(head.parameters(),lr=.018,weight_decay=.02)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(x)+base,y)
        loss.backward()
        opt.step()
    return head.eval().requires_grad_(False)


def run(args):
    torch.set_num_threads(3)
    parts = frozen_parts(args)
    cache, tok = parts[:2]
    args.output.mkdir(parents=True,exist_ok=False)
    results = {}
    for seed in (7,19,41):
        net = from_file(cache,tok,args.adaptive/f"mixed-{seed}.safetensors",args.device)
        head = train(parts,net,seed)
        save_file(head.state_dict(),args.output/f"address-{seed}.safetensors")
        rows = mixed(64,45194,"standard")
        fresh = mixed(64,177024,"standard")
        groups = dict(mixed=rows,fresh=fresh,missing=incomplete(fresh),
                      invert=mixed(64,45194,"standard",invert=True),nonce=mixed(64,45194,"nonce"))
        test, conditions = stress_cases()
        for name, facts in conditions.items():
            groups[name] = [Mixed(f,r.questions,("unknown",)*4 if name.startswith("no_") else r.answers,
                                  r.links,tuple("positive" if a!="unknown" else "absent" for a in r.answers))
                            for f,r in zip(facts,test)]
        data = {}
        for name, cases in groups.items():
            x = encode(tok,texts(cases,"facts"),args.device).view(len(cases),len(cases[0].facts),-1)
            data[name] = audit(parts,net,head,net.write(x),cases)
        results[seed] = data
        print(seed,{k:(v["adaptive"]["exact"],v["adaptive"]["complete"]) for k,v in data.items()},flush=True)
        (args.output/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","adaptive","bridge","drafts","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    run(p.parse_args())
