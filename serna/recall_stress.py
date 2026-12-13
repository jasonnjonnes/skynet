"""Supplementary component checks. No regional generation or training."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

from safetensors import safe_open
import torch

from .lexical_recall import Lexicon, load_recall
from .recall_trial import panel
from .verified_regional import checkpoint_tokenizer


def rename(episode, mapping):
    def change(text):
        for name, replacement in mapping.items():
            text=text.replace(name,replacement)
        return text
    return replace(episode,facts=tuple(map(change,episode.facts)),question=change(episode.question),
                   answer=change(episode.answer),foil=change(episode.foil))


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    tokenizer=checkpoint_tokenizer(args.base)
    lex=Lexicon(tokenizer,tokenizer.get_vocab_size())
    identity=json.loads((args.base/"base.json").read_text())["identity"]
    index=json.loads((args.base/"model.safetensors.index.json").read_text())
    with safe_open(args.base/index["weight_map"]["tokens.weight"],framework="pt") as f:
        table=f.get_slice("tokens.weight")[:lex.vocab].float()
    base=SimpleNamespace(identity=identity,core=SimpleNamespace(tokens=SimpleNamespace(weight=table)))
    head=load_recall(args.fit/"recall.safetensors",base)
    original=panel("independent",41703)
    vocabulary=sorted({e.answer for e in original})
    rosters=[vocabulary,["Soraya","Emilio","Yvette","Terrence"],
             ["Mabel","Isadora","Wallace","Rafael"],["Thandi","Roshan","Linnea","Gustav"]]
    train=(args.fit/"lessons.jsonl").read_text(encoding="utf8")
    report=[]
    for names in rosters:
        if any(name in train for name in names):
            raise ValueError("Name appeared in the training data")
        mapping=dict(zip(vocabulary,names,strict=True))
        rows=[rename(ep,mapping) for ep in original]
        frame=torch.tensor([lex.frame((*e.facts,e.question)) for e in rows])
        ids=head(table,frame).argmax(-1).tolist()
        hits=[i<len(x) and tuple(x[i,1:].tolist())==lex.encode(e.answer) for x,i,e in zip(frame,ids,rows)]
        item=dict(names=names,lengths=[sum(t!=0 for t in lex.encode(n)) for n in names],
                  correct=sum(hits),sets=sum(all(hits[i:i+4]) for i in range(0,len(hits),4)))
        print(item)
        report.append(item)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--fit",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    run(cli.parse_args())
