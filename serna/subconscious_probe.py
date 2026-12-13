"""Check next-token effects of optional writes on the actual regional model."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .custom import Event
from .language import _precision
from .retention_probe import load_models, versions, dump
from .subconscious_regional import RegionalLearner
from .subconscious_sleep import writer
from .world_sensor import WORDS


def first_tokens(tok):
    result = []
    for name in WORDS["test_state"]:
        code = tok.encode(" "+name,add_special_tokens=False).ids
        if code and code[0] not in result and code[0]!=tok.token_to_id("<unk>"):
            result.append(code[0])
    if len(result)<12:
        raise ValueError("Too few distinct next tokens")
    return result


def run(args):
    model,_,tok = load_models(args)
    dev = model.tokens.weight.device
    before = versions(model)
    ids = first_tokens(tok)
    targets = torch.tensor(ids[:min(len(ids)//2,16)],device=dev)
    other = torch.tensor(ids[-len(targets):],device=dev)
    names = ("Ana","Jo","Dan","Ben","Jen","Max","Kai","Mia","Eli","Sam","Tom","Ava","Lee","Zoe","Roy","Ivy")
    n = len(targets)
    pad = tok.token_to_id("<pad>")
    bos = tok.token_to_id("<bos>")
    results = {}
    for seed in args.seeds:
        optimizer = writer(args.store,seed,1000,dev)
        system = RegionalLearner(model,optimizer,vocabulary=tok.get_vocab_size())
        def read(prompt,memory=None):
            tokens = tok.encode_batch([prompt.format(name) for name in names[:n]],add_special_tokens=False)
            rows = [torch.tensor([bos]+e.ids) for e in tokens]
            x = torch.nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=pad).to(dev)
            with _precision(dev):
                _,r = system.read(x,torch.full((n,),Event.SPEECH,device=dev),model.initial_state(n),
                                  memory,valid=x.ne(pad),handoff="direct",update_memory=False)
            return r
        memory = system.empty(n)
        shuffled = system.empty(n)
        # One independent association per row. This is first-token priming,
        # and not a test of simultaneous multi-fact conversation.
        for i,prompt in enumerate(("{} walked to the","Today {} went to the",
                                   "{} arrived at the","Yesterday {} walked to the")):
            r = read(prompt,memory)
            wrong = read(prompt,shuffled)
            memory,d = system.learn(memory,r,targets,consolidate=i==3)
            shuffled,_ = system.learn(shuffled,wrong,targets.roll(1),consolidate=i==3)
        scores = {}
        for label,prompt,y in (("familiar","{} walked to the",targets),
                               ("reworded","Where did {} go? To the",targets),
                               ("other","{} drew a picture of a",other)):
            base = read(prompt)
            def loss(r):
                return F.cross_entropy(r.logits,y,reduction="none")
            initial = loss(base)
            scores[label] = {"baseline_nll":float(initial.mean())}
            for tag,state in (("fast",memory),("slow",memory.reset_to_slow()),("shifted",shuffled)):
                after = read(prompt,state)
                gain = initial-loss(after)
                scores[label][tag] = dict(gain=float(gain.mean()),improved=int((gain>0).sum()),
                                          top1=int((after.logits.argmax(-1)==y).sum()),
                                          max_logit_shift=float((after.logits-base.logits).abs().max()))
            if not torch.equal(read(prompt).logits,base.logits):
                raise RuntimeError("Unedited branch failed to restore logits")
        if versions(model)!=before or not torch.isfinite(memory.fast).all():
            raise RuntimeError("Invalid core probe")
        scores["matrices"] = list(memory.fast.shape)
        scores["contexts"] = n
        scores["vocabulary"] = tok.get_vocab_size()
        scores["strength"] = float(d.strength.mean())
        results[str(seed)] = scores
        print(seed,"n",n,"familiar, reworded, other NLL gain",
              [scores[k]["fast"]["gain"] for k in ("familiar","reworded","other")],flush=True)
    dump(args.store/"regional-active-vocab.json",results)
    print("Original logits restored exactly. Core parameter versions unchanged.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--base",type=Path,default=Path(".serna/serena-regional"))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--adaptive",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[7])
    torch.set_num_threads(3)
    with torch.no_grad():
        run(p.parse_args())
