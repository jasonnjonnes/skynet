"""Train an experimental neural association reader. Main checkpoint stays read-only."""
import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .context_trial import LENGTH, STREAMS, TRAIN, dump, get, grade, save_new
from .learned_scope import AssociationReader, calibrate_weights, draw, outcome_loss
from .scope_trial import first_is_on


SEEDS = (7,19,41)
MODES = ("native","embedding","random","shuffled","draft")
BUDGETS = (0,4,8,16,32)
STEPS = 384


def representation(bank, mode, seed, mean=None):
    mask = bank["mask"]
    if mode=="random":
        # The same token always has the same independent code in both processes.
        rng = torch.Generator().manual_seed(seed+32721)
        table = torch.randn(32768,bank["native"].size(-1),generator=rng)
        x = table[bank["ids"]]
    else:
        x = bank["native" if mode=="shuffled" else mode].float()
    if mean is None:
        mean = x[mask].mean(0)
    x = F.normalize(x-mean,dim=-1)*mask[...,None]
    return x,mean


def practice(args):
    root = args.store
    bank = load_file(root/"practice-tokens.safetensors")
    refs = load_file(root/"practice-refs.safetensors")
    # The calibration panel is reserved for local updates after offline fitting.
    training = torch.stack([refs[name] for name in sorted(refs) if name!="canonical"]).to(args.device)
    valid = bank["mask"].to(args.device)
    sign = (2*first_is_on().long()-1).to(args.device)
    saved, history = {}, {}
    for seed in SEEDS:
        for mode in MODES:
            start = time.monotonic()
            torch.manual_seed(seed)
            tag = str(seed)+"."+mode+"."
            x,center = representation(bank,mode,seed)
            x = x.to(args.device)
            net = AssociationReader(width=x.size(-1)).to(args.device)
            if mode=="native":
                print(sum(p.numel() for p in net.parameters()),"reader parameters",flush=True)
            optimizer = torch.optim.AdamW(net.parameters(),lr=.003, weight_decay=.01)
            gen = torch.Generator(device=args.device).manual_seed(seed+27)
            log = []
            for t in range(STEPS):
                rows, action, reward = draw(training, sign, gen, batch=32, shuffled=mode=="shuffled")
                optimizer.zero_grad(set_to_none=True)
                diff = net.difference(x,valid,rows)
                loss = outcome_loss(diff,action,reward)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                optimizer.step()
                log.append(loss.detach())
                if (t+1)%128==0:
                    value = torch.stack(log[-64:]).mean().item()
                    print(tag,t+1,"loss",round(value,5),"elapsed",round(time.monotonic()-start,1),flush=True)
            losses = torch.stack(log)
            if not torch.isfinite(losses).all():
                raise ArithmeticError("Reader diverged")
            history[tag] = losses.tolist()
            saved[tag+"center"] = center
            for name,v in net.state_dict().items():
                saved[tag+name] = v.detach().cpu().clone()
            del x, net, optimizer
    save_new(root,"readers",saved)
    dump(root/"loss.json",history)


def models(root,phase,device):
    saved = load_file(root/"readers.safetensors")
    bank = load_file(root/(phase+"-tokens.safetensors"))
    refs = load_file(root/(phase+"-refs.safetensors"))
    valid = bank["mask"].to(device)
    for seed in SEEDS:
        for mode in MODES:
            tag = str(seed)+"."+mode+"."
            x,_ = representation(bank,mode,seed,saved[tag+"center"])
            x = x.to(device)
            torch.manual_seed(seed)
            net = AssociationReader(width=x.size(-1)).to(device).eval().requires_grad_(False)
            if mode=="native":
                yield str(seed),"frozen",net,x,valid,refs,False
            state = {k[len(tag):]:v for k,v in saved.items() if k.startswith(tag) and k!=tag+"center"}
            net.load_state_dict(state)
            yield str(seed),mode,net,x,valid,refs,False
            if mode=="native":
                yield str(seed),"muted",net,x,valid,refs,True
            del x, net

def lexical(rows, canonical):
    """Prior combined word pairs. Average exact one-occurrence query words for phrases."""
    from .scope_policy import lexical_pairs, pair_counts, focus, local_pairs
    from .transfer_memory import words
    vocab = sorted({k for _,a,b in canonical for s in (a,b) for k in lexical_pairs(s)})
    values = []
    for q,a,b in rows:
        hits = []
        for term in words(q):
            if words(a).count(term)!=1 or words(b).count(term)!=1:
                continue
            def features(t):
                return (pair_counts(words(focus(term,t)),vocab), local_pairs(term,t,vocab))
            parts = [F.normalize(x-y,dim=0) for x,y in zip(features(a),features(b))]
            hits.append(F.normalize(torch.cat(parts),dim=0))
        values.append(torch.stack(hits).mean(0) if hits else torch.zeros(7*len(vocab)))
    return torch.stack(values)


def panels_from_disk(root,phase):
    texts = get(root,phase+"-texts")
    refs = load_file(root/(phase+"-refs.safetensors"))
    return {k:[tuple(texts[j] for j in row) for row in ids.tolist()] for k,ids in refs.items()}


def activities(source):
    return {k.split("-")[0]:v.unflatten(0,(STREAMS,LENGTH))
            for k,v in load_file(source/"activity.safetensors").items()}


@torch.inference_mode()
def calibrate(args):
    # Only the canonical cases, their chosen outcomes and activity codes can
    # influence the fast weights. No exam inputs exist in this process.
    feedback = load_file(args.scope/"practice.safetensors")
    v = activities(args.source)
    policy = {}
    def write(seed,mode,values):
        tag = seed+"."+mode
        features = values[feedback["indices"]]
        policy[tag] = calibrate_weights(features,v[seed][:,:TRAIN],feedback[seed],BUDGETS)
    for seed,mode,net,x,valid,refs,muted in models(args.store,"practice",args.device):
        diff = net.difference(x,valid,refs["canonical"].to(x.device),muted=muted)
        write(seed,mode,diff.tanh().cpu().unsqueeze(1))
    rows = panels_from_disk(args.store,"practice")["canonical"]
    baseline = lexical(rows,rows)
    for seed in v:
        write(seed,"lexical",baseline)
    save_new(args.store,"calibrated",policy)
    print("Stored",len(policy),"controllers. Practice budgets",BUDGETS)


@torch.inference_mode()
def test(args):
    # This stage never opens a reward table, the generator's cell labels,
    # the test answers or the audit key. Test-time inference is read-only.
    weights = load_file(args.store/"calibrated.safetensors")
    v = activities(args.source)
    result = {}
    def predict(seed,mode,name,z,reverse):
        params = weights[seed+"."+mode]
        state = v[seed][:,TRAIN:] @ params
        normal, swapped = state @ z.T, state @ reverse.T
        if not torch.isfinite(normal).all() or not torch.isfinite(swapped).all():
            raise ValueError("Nonfinite test scores")
        result[name+"/"+seed+"."+mode] = torch.stack((normal,swapped))
    for seed,mode,net,x,valid,refs,muted in models(args.store,"exam",args.device):
        names = list(refs)
        inputs = torch.cat(list(refs.values())).to(x.device)
        # Actually run both presentations. No inference from a negated logit.
        def apply(order):
            chunks = [net.difference(x,valid,r,muted=muted) for r in order.split(64)]
            return torch.cat(chunks).tanh().cpu().reshape(len(names),8,1)
        original = apply(inputs)
        swapped = apply(inputs[:,[0,2,1]])
        for i,key in enumerate(names):
            predict(seed,mode,key,original[i],swapped[i])
        print("Locked answers",seed,mode,flush=True)
    canonical = panels_from_disk(args.store,"practice")["canonical"]
    for name,rows in panels_from_disk(args.store,"exam").items():
        z = lexical(rows,canonical)
        rev = lexical([(q,b,a) for q,a,b in rows],canonical)
        for seed in v:
            predict(seed,"lexical",name,z,rev)
    check = load_file(args.store/"calibrated.safetensors")
    if any(not torch.equal(v,check[k]) for k,v in weights.items()):
        raise RuntimeError("A policy changed during evaluation")
    save_new(args.store,"decisions",result)

def score(args):
    from statistics import mean
    from .scope_trial import summarize
    # Keep the previous benchmark's consequences fixed. Neither reader sees
    # these keys, nor any outcome from the unselected side in practice.
    audit = [m for m in get(args.source,"audit") if m["phase"]=="test"]
    red_on = torch.tensor([m["red_on"] for m in audit]).view(STREAMS,-1)
    winner = torch.tensor([m["winner"] for m in audit]).view(STREAMS,-1)
    keys = get(args.source,"test-key")
    answers = get(args.source,"test-answers")
    outcomes = torch.tensor([[[sum(grade(w,gold))/6 for w in options[:2]]
                               for options,gold in zip(answers[str(s)],keys,strict=True)] for s in SEEDS])
    outcomes = outcomes.view(len(SEEDS),STREAMS,LENGTH-TRAIN,2)
    if not torch.equal(torch.nn.functional.one_hot(winner,2).float().expand_as(outcomes),outcomes):
        raise ValueError("Cached downstream answers no longer match this environment")
    choices = load_file(args.store/"decisions.safetensors")
    forms = sorted({k.split("/")[0] for k in choices})
    modes = ("native","draft","embedding","random","frozen","muted","shuffled","lexical")
    panels = {}
    for name in forms:
        panel = panels[name] = {}
        for mode in modes:
            logits = torch.stack([choices[name+"/"+str(s)+"."+mode] for s in SEEDS])
            normal = logits[:,0,-1]
            reverse = logits[:,1,-1]
            stats,_ = summarize(normal,outcomes,red_on,winner)
            swap = (first_is_on() != red_on[...,None])
            desired_b = swap ^ winner[...,None].bool()
            both = ((normal<0)==desired_b) & ((reverse<0)!=desired_b)
            stats["both_orders"] = both.float().mean().item()
            stats["by_budget"] = [((x<0)==desired_b).float().mean().item()
                                  for x in logits[:,0].unbind(1)]
            if name=="label":
                for k in ("query_flip","query_stay","distractor"):
                    del stats[k]
            panel[mode] = stats
    summary = {}
    for group in ("canonical","reordered","novel","label","old6","old8","direct","matched","reference"):
        names = [name for name in panels if name.split("_")[0]==group]
        summary[group] = {}
        for mode in modes:
            group_stats = {}
            for key in panels[names[0]][mode]:
                vals = [panels[name][mode][key] for name in names]
                group_stats[key] = ([mean(v) for v in zip(*vals,strict=True)]
                                    if isinstance(vals[0],list) else mean(vals))
            summary[group][mode] = group_stats
    print("Accuracy by group",*modes)
    for k,s in summary.items():
        print(k,*[round(100*s[m]["answers"],2) for m in modes])
    dump(args.store/"report.json",dict(budgets=BUDGETS,seeds=SEEDS,summary=summary,panels=panels))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","calibrate","test","score"))
    for name in ("store","source","scope"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.stage=="fit":
        practice(args)
    elif args.stage=="calibrate":
        calibrate(args)
    elif args.stage=="test":
        test(args)
    else:
        score(args)


if __name__=="__main__":
    main()
