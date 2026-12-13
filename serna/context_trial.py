"""Does the learned writer use a situation when the activity alone is uninformative?"""
import argparse
from itertools import product
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from .feedback_trial import ALT, get, grade
from .learning_curve import ACTIVITIES, observations, save_new
from .retention_probe import dump, load_models, versions
from .transfer_challenge import _pair
from .transfer_memory import HALF, Lexicon, WIDTH
from .transfer_trial import models

STREAMS, TRAIN, LENGTH = 16, 32, 64
STYLES = ("same", "surround", "light", "lit", "syntax")


def situation(red_on, red_first, style):
    def clause(red):
        color = "red" if red else "blue"
        value = red == red_on
        state = "on" if value else "off"
        if style == "lit":
            state = "lit" if value else "dark"
        if style == "syntax":
            return f"The lamp that is {color} is {state}."
        item = "light" if style == "light" else "lamp"
        return f"The {color} {item} is {state}."
    text = f"{clause(red_first)} {clause(not red_first)}"
    if style == "surround":
        text = "I looked around the room. " + text + " The room was quiet."
    return text


def design(seed=178319, streams=STREAMS):
    rng = random.Random(seed)
    rows = {k:[] for k in ("examples","facts","questions","practice-key","test-key","audit")}
    cues = {style:[] for style in STYLES}
    used = set()
    def noun():
        while True:
            value = "".join(rng.choices("bdfgklmnprstvwxz",k=6))
            if value not in used:
                used.add(value)
                return value

    for s in range(streams):
        verbs = ACTIVITIES if s%2==0 else ALT
        red_reliable = set(rng.sample(verbs,2))
        for phase in ("practice","test"):
            grid = list(product(verbs,(False,True),(False,True),(False,True)))
            rng.shuffle(grid)
            for verb, truth, red_first, first_red_on in grid:
                position = len(rows["examples"])
                relation = "is "+noun()+" by"
                a,b,x,y = [noun() for _ in range(4)]
                order = rng.sample(range(3),3)
                candidates = []
                winner = int(first_red_on != (verb in red_reliable))
                for i in range(2):
                    value = x if truth == (i == winner) else y
                    triple = [f"A {a} {relation} {b}.", f"{b.capitalize()} {verb} {x}.",
                              f"A {a} {verb} {value}."]
                    candidates.append([triple[j] for j in order])
                for style in STYLES:
                    cues[style].append([situation(red,red_first,style)
                                        for red in (first_red_on,not first_red_on)])
                rows["examples"].append(candidates)
                rows["audit"].append(dict(verb=verb, winner=winner, truth=truth, order=red_first,
                                          red_on=first_red_on, stream=s, phase=phase))
                key = []
                for inputs,q,answers,_ in _pair("nonce",seed,position+1):
                    rows["facts"].append([line.replace("is made of",relation) for line in inputs])
                    rows["questions"].append(q)
                    key.append(answers if truth else ["unknown"]*len(q))
                rows[phase+"-key"].append(key)
    rows["cues"] = cues
    return rows


def prepare(args):
    for name, values in design().items():
        dump(args.store / (name+".json"), values)


def capture(args):
    from .custom import Event
    from .language import _precision
    from .two_fact_drafts import capture as drafts
    root = args.store
    if args.drafts.exists():
        raise FileExistsError(args.drafts)
    cues = get(root,"cues")
    titles = sorted({q for row in get(root,"questions") for q in row})
    texts = [" ".join(c) for pair in get(root,"examples") for c in pair]
    model, _, tok = load_models(args)
    before = versions(model)
    dev = model.tokens.weight.device
    bos, pad = tok.token_to_id("<bos>"), tok.token_to_id("<pad>")

    def observe(ids, state=None):
        x = torch.nn.utils.rnn.pad_sequence(ids,batch_first=True,padding_value=pad).to(dev)
        fresh = state is None
        with _precision(dev):
            return model.observe(x,torch.full((len(x),),Event.SPEECH,device=dev),
                                 model.initial_state(len(x)) if fresh else state,
                                 valid=x.ne(pad), update_memory=fresh, handoff="direct" if fresh else "auto")

    with torch.inference_mode():
        question_states = drafts(model,tok,titles)
        info = json.loads(args.cache.with_suffix(".json").read_text())
        save_file(question_states, args.drafts, metadata={"questions":json.dumps(titles),
                                                          "digest":info["source_digest"]})
        unique = sorted({text for pairs in cues.values() for pair in pairs for text in pair})
        cache = {}
        for text in unique:
            ids = [bos]+tok.encode(text,add_special_tokens=False).ids
            cache[text] = observe([torch.tensor(ids)])
        banks = {}
        for style,pairs in cues.items():
            steps = [cache[text] for pair in pairs for text in pair]
            for source,arr in (("cue",[z.state.subconscious for z in steps]),
                               ("address",[z.memory_address for z in steps])):
                banks[style+"-"+source] = torch.cat(arr).float().cpu().view(-1,2,model.config.subconscious_width)
        # Hand off the *whole* state across events for the actual report.
        # Swap only the cue for the test intervention.
        ids = [torch.tensor([bos]+x.ids) for x in tok.encode_batch(texts,add_special_tokens=False)]
        for mode in ("normal","swap"):
            pieces = []
            order = [cache[pair[i]].state for pair in cues["same"]
                     for i in ((0,1) if mode=="normal" else (1,0))]
            for i in range(0,len(ids),8):
                group = order[i:i+8]
                state = type(group[0])(**{
                    k:torch.cat([getattr(s,k) for s in group],dim=int(k=="recurrence"))
                    for k,v in vars(group[0]).items() if v is not None})
                report = observe(ids[i:i+8],state)
                pieces.append(report.state.subconscious.float().cpu())
                if i%512==0:
                    print(mode,i,"of",len(ids),flush=True)
            banks["report-"+mode] = torch.cat(pieces).view(-1,2,model.config.subconscious_width)
        if before != versions(model) or not all(torch.isfinite(x).all() for x in banks.values()):
            raise RuntimeError("Invalid run")
        save_new(root,"native",banks)
        print(len(unique),"cue states, core unchanged")


def encode(args):
    from .transfer_evidence import apply
    root=args.store
    examples,facts=get(root,"examples"),get(root,"facts")
    texts=[s for row in facts for s in row]
    saved={}
    for seed,net,tok in models(args):
        if seed=="old":
            continue
        lex=Lexicon(tok,net.codes,texts)
        tokens=lex.encode(texts).view(len(facts),9,WIDTH)
        base=torch.cat([net.write(lex,chunk) for chunk in tokens.split(64)])
        coeff, identities=[],[]
        for i,pair in enumerate(examples):
            # Each proposed write observes its own report in isolation.
            separate=[observations(net,tok,[triple]) for triple in pair]
            e,v=[torch.cat(items) for items in zip(*separate)]
            if (v[0] @ v[1]) < .99:
                raise ValueError("Conflicting activity extraction")
            # Symmetrize sub-word roundoff to exclude the location of the
            # repeating noun as a side channel. Both choices share the verb.
            identities.append(F.normalize(v.mean(0),dim=0))
            slot=slice(2*i,2*i+2)
            memory=[apply(net,lex,tokens[slot],base[slot],item)[...,3*HALF]
                    for item in (e[:1],e[1:],e)]
            coeff.append(torch.stack(memory))
            if (i+1)%256==0:
                print(seed,"encoded",i+1,flush=True)
        saved[seed+"-coeff"]=torch.stack(coeff)
        saved[seed+"-activity"]=torch.stack(identities)
        saved[seed+"-base"]=base
        distinct=(saved[seed+"-coeff"][:,0]!=saved[seed+"-coeff"][:,1]).flatten(1).any(1)
        print(seed,"different writes",int(distinct.sum()),"/",len(examples))
    save_new(root,"proposals",saved)


def rewards(args):
    root = args.store
    key = get(root,"practice-key")
    values = {}
    for seed, decisions in get(root,"practice-answers").items():
        rates = [[sum(grade(a,y))/6 for a in writes[:2]]
                 for writes,y in zip(decisions,key,strict=True)]
        values[seed] = torch.tensor(rates).view(STREAMS, TRAIN, 2)
    save_new(root,"reward-table",values)


def features(args, training):
    from .context_policy import projection, text_features, contrast
    from .span_memory import load_source
    cache,tok=load_source(args.cache,"cpu")
    projected=projection(cache)
    random_table=torch.randn(projected.shape, generator=torch.Generator().manual_seed(91378))
    native=load_file(args.store/"native.safetensors")
    cues=get(args.store,"cues")
    train_cues={c for i,pair in enumerate(cues["same"]) if i%LENGTH<TRAIN for c in pair}
    def portion(tensor):
        view=tensor.unflatten(0,(STREAMS,LENGTH))
        return view[:,:TRAIN] if training else view[:,TRAIN:]
    for style in (("same",) if training else STYLES):
        cue=portion(native[style+"-cue"])
        address=portion(native[style+"-address"])
        result={"cue":contrast(cue), "context_only":contrast(cue), "sham":contrast(cue),
                "address":contrast(address), "residual":contrast(cue-.25*address)}
        for kind in ("binding","random","pair","literal","bag","adjacent","span"):
            table=random_table if kind=="random" else projected
            pairs=[pair for i,pair in enumerate(cues[style]) if (i%LENGTH<TRAIN)==training]
            raw=text_features(pairs,kind,train_cues,tok,table).unflatten(0,(STREAMS,-1))
            result[kind]=contrast(raw)
        if style=="same":
            result["post"]=contrast(portion(native["report-normal"]))
            result["legacy"]=portion(native["report-normal"])
            result["activity"]=result["legacy"]
        yield style,result
        if style=="same" and not training:
            swap={k:-v for k,v in result.items()}
            swap["post"]=contrast(portion(native["report-swap"]))
            swap["legacy"]=portion(native["report-swap"])
            swap["activity"]=swap["legacy"]
            yield "swap",swap


def evaluate(args, training):
    from .context_policy import select
    from .feedback_trial import play
    root=args.store
    activities=load_file(root/"activity.safetensors")
    table=load_file(root/"reward-table.safetensors") if training else None
    saved={} if training else load_file(root/"critics.safetensors")
    output={}
    for style,variants in features(args,training):
        output[style]={}
        for tag,x in activities.items():
            seed=tag.split("-")[0]
            v=x.unflatten(0,(STREAMS,LENGTH))
            v=v[:,:TRAIN] if training else v[:,TRAIN:]
            results={}
            for mode,h in variants.items():
                prefix=seed+"-"+mode+"-"
                def feedback(t,choice):
                    reward=table[seed][torch.arange(STREAMS),t,choice]
                    if mode=="sham":
                        reward=reward.roll(1+(11*t)%(STREAMS-1))
                    return reward
                outcome=feedback if training else None
                if mode in ("legacy","activity"):
                    initial=None if training else {k[len(prefix):]:y for k,y in saved.items()
                                                   if k.startswith(prefix)}
                    action,params=play("joint" if mode=="legacy" else "activity",h,
                                       v[:,:,None].expand(-1,-1,2,-1),feedback=outcome,snapshot=initial)
                    if training:
                        saved.update({prefix+k:y for k,y in params.items()})
                    elif any(not torch.equal(initial[k],y) for k,y in params.items()):
                        raise RuntimeError("Legacy controller changed during recall")
                else:
                    action,weights=select(h,v,mode="cue" if mode=="context_only" else "product",
                                          reward=outcome, weights=None if training else saved[prefix+"matrix"])
                    if training:
                        saved[prefix+"matrix"]=weights
                results[mode]=action.tolist()
            output[style][seed]=results
        print("Locked decisions",style,flush=True)
    if training:
        save_new(root,"critics",saved)
    else:
        original=load_file(root/"critics.safetensors")
        if not all(torch.equal(original[k],v) for k,v in saved.items()):
            raise RuntimeError("A held-out call changed the policy")
    dump(root/("practice-choices.json" if training else "test-choices.json"),output)


def report(args):
    import numpy as np
    root=args.store
    correct=get(root,"test-key")
    meta=[r for r in get(root,"audit") if r["phase"]=="test"]
    truth=np.array([m["winner"] for m in meta])
    positive=np.array([m["truth"] for m in meta])
    all_rows=get(root,"test-answers")
    choices=get(root,"test-choices")
    runs={}
    for style, data in choices.items():
        runs[style]={}
        for mode in next(iter(data.values())):
            rates,decisions=[],[]
            for key,policies in data.items():
                selected=np.asarray(policies[mode]).flatten()
                intended=1-truth if style=="swap" else truth
                decisions.append(selected==intended)
                if style!="swap":
                    rates.append([sum(grade(options[a],y))/6 for options,a,y in
                                  zip(all_rows[key],selected,correct,strict=True)])
            choice=np.asarray(decisions).astype(float)
            stats={"selection":float(choice.mean()),"by_fit":choice.mean(1).tolist()}
            if rates:
                rates=np.asarray(rates)
                stats.update(answers=float(rates.mean()),positive=float(rates[:,positive].mean()),
                             abstention=float(rates[:,~positive].mean()))
            runs[style][mode]=stats
    # Resample streams, not questions or encoder fits.
    rng=np.random.default_rng(62112)
    indices=rng.integers(STREAMS,size=(5000,STREAMS))
    for mode,stats in runs["same"].items():
        decisions=np.array([data[mode] for data in choices["same"].values()])
        flipped=np.array([data[mode] for data in choices["swap"].values()])
        hits=decisions==truth.reshape(STREAMS,-1)
        stats["changed_on_swap"]=float((decisions!=flipped).mean())
        stats["both_correct"]=float((hits & (decisions!=flipped)).mean())
        stats["paired"]={}
        for other in ("activity","legacy","sham","pair","literal"):
            control=np.array([data[other] for data in choices["same"].values()])
            gap=hits.mean((0,2))-(control==truth.reshape(STREAMS,-1)).mean((0,2))
            stats["paired"][other]={"gain":float(gap.mean()),
                                     "interval":np.quantile(gap[indices].mean(1),[.025,.975]).tolist()}
    runs["equal"]={"answers":float(np.mean([sum(grade(row[2],y))/6 for rows in all_rows.values()
                                          for row,y in zip(rows,correct,strict=True)]))}
    for mode,stats in runs["same"].items():
        print(mode,"select/QA/both",*[round(100*stats[k],2) for k in ("selection","answers","both_correct")],
              "variants", [round(100*runs[s][mode]["answers"],2) for s in STYLES[1:] if mode in runs[s]])
    dump(root/"report.json",runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","capture","encode","decode","rewards","practice","test","report"])
    p.add_argument("--base",type=Path,default=Path(".serna/serena-regional"))
    p.add_argument("--device",default="cuda")
    for name in ("store","cache","adaptive","fits","bridge"):
        p.add_argument("--"+name,type=Path,required=name=="store")
    args=p.parse_args()
    args.blind=True
    args.drafts=args.store/"drafts.safetensors"
    args.store.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    print(args.stage,flush=True)
    if args.stage=="capture":
        return capture(args)
    with torch.inference_mode():
        if args.stage=="prepare":
            return prepare(args)
        if args.stage=="encode":
            return encode(args)
        if args.stage=="decode":
            from .feedback_trial import decode
            return decode(args, length=LENGTH, train=TRAIN)
        if args.stage=="rewards":
            return rewards(args)
        if args.stage=="report":
            return report(args)
        return evaluate(args,args.stage=="practice")


if __name__ == "__main__":
    main()
