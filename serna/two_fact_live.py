"""Restart audit for the full regional checkpoint and the learned decision layer."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .adaptive_facts import AdaptiveRecall, HaltAdapter, mixed, run_batch
from .custom import Event
from .custom_io import load_checkpoint
from .language import _apply_language_weights, _greedy_answers, _overlay_report, _precision
from .memory_bridge import prompts
from .span_memory import LIMIT, decode, load_source
from .two_fact import ROW, encode, from_file, score, texts
from .two_fact_audit import cases
from .two_fact_data import Episode
from .two_fact_loop import frozen_parts


def demo():
    questions = tuple(f"Where is the {c} car?" for c in ("red","green","blue","white"))
    own = ("Helen owns the red car.", "Peter owns the green car.", "Robin owns the blue car.")
    park = ("Robin parked their car at the depot.", "Helen parked their car at the airport.",
            "Peter parked their car at the chapel.")
    return Episode(own, park, questions, ("airport","chapel","depot","unknown"),
                   ("Helen","Peter","Robin","unknown"))


def panels():
    data = cases()
    subset = {k:data[k][:8] for k in ("standard","rotate_owners","rotate_places","both","reorder",
                                      "new_colors","reversed","reworded","nonce")}
    subset["demo"] = [demo()]
    for name in ("mixed","inverted"):
        rows = mixed(8,482931,split="standard",invert=name=="inverted")
        # The decision layer sees one untyped collection. Both write phases
        # can contain direct facts or unrelated events in these mixed panels.
        subset[name] = [Episode(r.facts[:3],r.facts[3:],r.questions,r.answers,r.first) for r in rows]
    return subset


@torch.no_grad()
def write(args):
    cache, tok = load_source(args.cache,"cpu")
    target = args.store / (args.stage+".safetensors")
    args.store.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    model = args.adaptive / "mixed-7.safetensors"
    net = from_file(cache,tok,model,"cpu")
    values = {}
    for key, items in panels().items():
        tokens = encode(tok, texts(items,args.stage), "cpu").view(len(items),3,-1)
        values[key] = net.write(tokens)
    save_file(values,target,metadata={"digest":hashlib.sha256(model.read_bytes()).hexdigest()})
    print("Wrote", target, flush=True)


def load_memories(args, device):
    identity = hashlib.sha256((args.adaptive/"mixed-7.safetensors").read_bytes()).hexdigest()
    result = []
    for key in ("ownership","parking"):
        with safe_open(args.store/(key+".safetensors"),framework="pt",device=str(device)) as f:
            if f.metadata()["digest"] != identity:
                raise ValueError("Incompatible learned writer")
            values={k:f.get_tensor(k) for k in f.keys()}
        if any(x.shape[1:]!=(3,ROW) or not torch.isfinite(x).all() for x in values.values()):
            raise ValueError("Invalid fast weights")
        result.append(values)
    return result

@torch.no_grad()
def native_answer(model, net, head, bridge, tok, bank, question):
    # One identical causal prefix for each parallel output slot. No answer
    # prefix is supplied and no text is handed from one retrieval to the next.
    device = bank.device
    ids = torch.tensor(prompts(tok,[question]),device=device).repeat(LIMIT,1)
    valid = torch.ones_like(ids,dtype=torch.bool)
    event = torch.full((LIMIT,),Event.SPEECH,device=device)
    table = model.tokens.weight[:tok.get_vocab_size()]
    hooks = AdaptiveRecall(net,bank,encode(tok,[question],device),bridge,table,adapter=head)
    with _precision(device):
        step = model.observe(ids,event,model.initial_state(LIMIT),update_memory=False,
                             handoff="direct",valid=valid,before_reasoning=hooks.before,
                             after_revision=hooks.revise,amend_decision=hooks.amend,max_revisions=1)
    scores = model.speech_logits(step.hidden[:,-1].float(),len(table)).float()[None]
    return decode(tok,scores)[0], float(step.reasoning.depth[:,-1].float().mean())


@torch.no_grad()
def full_context(model,tok,rows):
    result = []
    for row in rows:
        facts = " ".join(row.ownership+row.parking)
        inputs = [[tok.token_to_id("<bos>")] + tok.encode(
            "Question: " + q + "\nPassage: " + facts + "\nAnswer:",
            add_special_tokens=False).ids for q in row.questions]
        result.extend(_greedy_answers(model,tok,inputs,length=256,max_new_tokens=LIMIT))
    return result


@torch.no_grad()
def live(args):
    parts = frozen_parts(args)
    cache,tok,_,_,table,_,bridge = parts
    net = from_file(cache,tok,args.adaptive/"mixed-7.safetensors",args.device)
    head = HaltAdapter().to(args.device)
    head.load_state_dict(load_file(args.adaptive/"gate-7.safetensors",device=args.device))
    head.eval().requires_grad_(False)
    ownership, parking = load_memories(args,args.device)
    source = Path(json.loads(args.cache.with_suffix(".json").read_text())["source"])
    _overlay_report(args.base,source)
    torch.cuda.set_per_process_memory_fraction(.8)
    print("Loading full frozen Serena for fresh-session test", flush=True)
    model, _ = load_checkpoint(args.base,torch.device(args.device))
    _apply_language_weights(model,source)
    model.eval().requires_grad_(False)
    model.enable_batched()
    torch.cuda.empty_cache()
    if not torch.equal(table, model.tokens.weight[:len(table)]):
        raise ValueError("Wrong output head")
    results = {}
    for k, rows in panels().items():
        bank = torch.cat((ownership[k],parking[k]),1)
        guesses, depth = [], []
        for i in range(0,len(rows),4):
            _, answers, _, fraction = run_batch(parts,net,bank[i:i+4],
                                                texts(rows[i:i+4],"questions"),head)
            guesses.extend(answers)
            depth.extend(fraction.tolist())
        truth = texts(rows,"answers")
        result = dict(cached=score(guesses,truth),predictions=guesses,revision=depth)
        if k in ("demo","standard","rotate_owners","rotate_places","both","mixed","inverted","nonce","reworded"):
            direct, revisited = [], []
            # The full network bypasses the cache. Keep the wider matched
            # panel above to test parity against the direct computation.
            for i,row in enumerate(rows[:4]):
                for question in row.questions:
                    value, amount = native_answer(model,net,head,bridge,tok,bank[i:i+1],question)
                    direct.append(value)
                    revisited.append(amount)
            result["live"] = score(direct,truth[:len(direct)])
            result["live"].update(predictions=direct, revision=revisited,
                                  agrees=sum(a==b for a,b in zip(direct,guesses)))
        if k in ("standard","demo","mixed"):
            baseline = full_context(model,tok,rows[:4])
            result["context"] = score(baseline,truth[:len(baseline)])
            result["context"]["predictions"] = baseline
        results[k] = result
        print(k, result["cached"]["exact"],result.get("live",{}).get("exact"),
              result.get("context",{}).get("exact"),guesses[:4],flush=True)
        args.output.write_text(json.dumps(results,indent=2,allow_nan=False))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["ownership","parking","recall"])
    for k in ("cache","models","store","adaptive","drafts","bridge"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--base",type=Path, default=Path(".serna/serena-regional"))
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.stage != "recall":
        write(args)
    elif not args.output or args.output.exists():
        p.error("Choose a fresh --output file")
    else:
        args.device = "cuda"
        live(args)


if __name__ == "__main__":
    main()
