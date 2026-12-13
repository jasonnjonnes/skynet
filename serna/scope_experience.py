"""Generate practice experiences and cache frozen per-token observations separately."""
import argparse
from pathlib import Path
import random

import torch

from .context_trial import dump, save_new
from .scope_trial import CANONICAL, COLORS, grid, label_grid


NAMES = ("red", "blue", "green", "black", "white", "purple", "gray", "teal",
         "navy", "cyan", "lime", "tan", "coral", "beige", "maroon", "peach")
PLACES = ("desk", "sink", "chair", "bench", "clock", "shelf", "mirror", "table",
          "gate", "bed", "sofa", "piano", "cabinet", "stairs", "tree", "window")


def practice_panels():
    rng = random.Random(7288331)
    panels = {"canonical":grid(CANONICAL, COLORS)}
    # Both literal states, both possible referents, and both directions of
    # negation are crossed. Positions and alignments never go to the network.
    styles = (
        ("The {} lamp is @.", "The {} lamp is @.", " "),
        ("The {} lamp is @", "the {} lamp is @.", " but "),
        ("The {} light remains @.", "The {} light remains @.", " "),
        ("The {} lamp in here is @", "the {} one outside is @.", " and "),
        ("The {} light next to the {} is @.", "The {} light next to the {} is @.", " "),
        ("The {} lamp by the {} is @", "the {} lamp by the {} is @.", ", while "),
        ("I see that the {} lamp above the {} is @.", "I see that the {} lamp above the {} is @.", " "),
        ("The {} lamp facing the {} at the back of the room is @.",
         "The {} lamp facing the {} near the door is @.", " "),
    )
    for form,(left,right,sep) in enumerate(styles):
        for i in range(8):
            a,b = rng.sample(NAMES,2)
            x,y = rng.sample(PLACES,2)
            l,r = left.format("{color}",x), right.format("{other}",y)
            pair = (l.replace("@","not {state}")+sep+r.replace("@","{other_state}"),
                    l.replace("@","{state}")+sep+r.replace("@","not {other_state}"))
            rows = grid(pair, (a,b))
            panels[f"form{form}_{i}"] = rows
            if form >= 4:
                panels[f"place{form}_{i}"] = [((x,y)[j%2], p, q) for j,(_,p,q) in enumerate(rows)]
    return panels


def exam_panels():
    from .scope_phrases import PHRASES as first
    from .scope_replication import PHRASES as second
    from .association_phrases import PHRASES, REFERENCE
    colors = ("yellow","pink")
    panels = {"canonical":grid(CANONICAL,COLORS), "reordered":grid(CANONICAL,COLORS[::-1]),
              "novel":grid(CANONICAL, colors), "label":label_grid()}
    for prefix,forms,palette in (("old6",first,("amber","violet")), ("old8",second,("orange","silver")),
                                  ("direct",PHRASES,colors)):
        for name,a,b in forms:
            panels[prefix+"_"+name] = grid((a,b), palette)
    for name,a,b,q0,q1 in REFERENCE:
        rows = grid((a,b), colors)
        panels["reference_"+name] = [((q0,q1)[j%2],p,q) for j,(_,p,q) in enumerate(rows)]
        # Same reports, colors as queries. This isolates the cost of referring
        # to the object indirectly from the cost of longer sentences.
        panels["matched_"+name] = rows
    return panels


def index(panels):
    texts = sorted({text for rows in panels.values() for row in rows for text in row})
    address = {text:i for i,text in enumerate(texts)}
    refs = {key:torch.tensor([[address[t] for t in row] for row in rows])
            for key,rows in panels.items()}
    return texts,refs


def observe_bank(model, tok, texts, batch=8):
    """Each report or question is a fresh speech event. Discard BOS and padding."""
    from .custom import Event
    from .language import _precision
    from .retention_probe import versions
    before = versions(model)
    device = model.tokens.weight.device
    bos, pad = tok.token_to_id("<bos>"),tok.token_to_id("<pad>")
    raw = tok.encode_batch([" "+s for s in texts],add_special_tokens=False)
    tokens = [torch.tensor(x.ids) for x in raw]
    ids = torch.nn.utils.rnn.pad_sequence(tokens,batch_first=True,padding_value=pad)
    if not ids.ne(pad).any(1).all():
        raise ValueError("Empty experience")
    shape = (*ids.shape,model.config.width)
    out = {k:torch.zeros(shape,dtype=torch.bfloat16) for k in ("native","draft","embedding")}
    order = sorted(range(len(texts)),key=lambda i:len(tokens[i]))
    revised = 0
    with torch.inference_mode():
        for start in range(0,len(texts),batch):
            idx = order[start:start+batch]
            width = len(tokens[idx[-1]])
            x = torch.nn.functional.pad(ids[idx,:width],(1,0),value=bos).to(device)
            with _precision(device):
                obs = model.observe(x, torch.full((len(x),),Event.SPEECH,device=device),
                                    model.initial_state(len(x)), valid=x.ne(pad),
                                    handoff="direct",update_memory=False)
            revised += int((obs.reasoning.depth[:,1:]>0).sum())
            for key,hidden in (("native",obs.hidden),("draft",obs.reasoning.drafts[0]),
                               ("embedding",model.tokens(x))):
                val = hidden[:,1:].masked_fill(x[:,1:,None].eq(pad),0)
                out[key][idx,:width] = val.to("cpu",dtype=torch.bfloat16)
            if start%128 == 0:
                print("Captured",start+len(idx),"of",len(texts),flush=True)
    if before != versions(model) or not all(t.isfinite().all() for t in out.values()):
        raise RuntimeError("Invalid frozen observation run")
    print("Unchanged core,",revised,"reviewed tokens of",int(ids.ne(pad).sum()),flush=True)
    return {**out,"ids":ids,"mask":ids.ne(pad)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("practice","exam"))
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path(".serna/serena-regional"))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--adaptive",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    args.store.mkdir(parents=True,exist_ok=True)
    if args.phase == "exam" and not (args.store/"readers.safetensors").is_file():
        raise RuntimeError("Freeze the readers before constructing test inputs")
    panels = practice_panels() if args.phase=="practice" else exam_panels()
    texts, refs = index(panels)
    from .retention_probe import load_models
    model,_,tok = load_models(args)
    bank = observe_bank(model,tok,texts)
    save_new(args.store,args.phase+"-tokens",bank)
    save_new(args.store,args.phase+"-refs",refs)
    dump(args.store/(args.phase+"-texts.json"),texts)


if __name__ == "__main__":
    main()
