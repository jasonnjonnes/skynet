"""Short paired memory interference study, with no world boundary input."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from safetensors.torch import save_file
import torch

from .base import load_base
from .context_memory import HAZARD
from .continuous_run import experience, BUDGETS
from .continuous_worlds import curriculum, SEEDS
from .learner_generations import branch, Config, _versions, _verify
from .pathway_exam import _arm
from .uncapped_study import fingerprint, pristine, save
from .world_value import fork


LANES = 6
REPEATS = 3
MODES = ("lifetime","inferred")


@torch.no_grad()
def revisit(net,table,state,worlds):
    """Measure access after the stream, separately for every earlier lesson.

    Only the original public observations serve as reminders. Each fork
    starts at the same endpoint and is discarded after its two forecasts.
    """
    rows = torch.arange(len(state.context),device=table.device)
    results = []
    for w in worlds:
        prior = fork(state,rows)
        q = w.q.to(table.device)
        before = net.predict(prior,q,table)
        after,_ = net.observe(prior,w.x[:,:4].to(table.device),w.y[:,:4].to(table.device),table)
        results.append(torch.stack((before,net.predict(after,q,table)),1).cpu())
    return torch.stack(results)


def follow(base,folder,index,mode,worlds):
    writer = branch(base,2048,Config(),index)
    writer.requires_grad_(True)
    initial = fingerprint(writer)
    opt = torch.optim.AdamW(writer.parameters(),lr=.0007,weight_decay=0.)
    scores,history,spans,bias = [],[],[],[]
    with _arm(base,False,False):
        net,table = base.net,base.table
        state = net.empty(LANES,infer_context=mode=="inferred")
        for i,w in enumerate(worlds,1):
            state,out,record = experience(net,table,state,w.x,w.y,w.q,opt)
            if (record["readings"],record["events"],record["adam_step"])!=(16*i,5*i,i):
                raise RuntimeError("Lost history or optimizer continuity")
            scores.append(out)
            history.append(record)
            view = state.memory if state.working is None else state.working
            spans.append(view.count.flatten().cpu())
            bias.append((view.evidence[:,:,0]/view.count.squeeze(-1)).abs().cpu())
        final = fingerprint(writer)
        if final==initial:
            raise RuntimeError("Expected learned writer")
        # Exclude the entire final round to allow intervening experiences.
        recall = revisit(net,table,state,worlds[:-3])
        if fingerprint(writer)!=final or not recall.isfinite().all():
            raise RuntimeError("Invalid read-only recall")
    stem = f"{index}-{mode}"
    path = folder/(stem+".safetensors")
    save_file(dict(scores=torch.stack(scores),revisit=recall,spans=torch.stack(spans),
                   bias=torch.stack(bias)),path)
    save(folder/(stem+".json"),dict(initial=initial,final=final,history=history,
         checksum=sha256(path.read_bytes()).hexdigest()))
    return initial


def run(base,folder,*,offset=0):
    base._check()
    if offset not in (0,REPEATS) or base.net.bits!=12 or base.net.writer.expansion is not None:
        raise ValueError("Use the clean regional parent")
    folder.mkdir(exist_ok=False,parents=True)
    save(folder/"plan.json",dict(parent=base.identity,seeds=SEEDS[offset:offset+REPEATS],lanes=LANES,
         modes=MODES,hazard=HAZARD,budgets=BUDGETS,writer_width=2048,
         primary="early improvement over arrival on analogous tasks in final two rounds",
         secondary="first two rounds, new rules, repeated decisions and earlier lessons with 0/4 reminders"))
    locked = _versions(base)
    start = perf_counter()
    for i in range(offset,offset+REPEATS):
        worlds = curriculum(i,lanes=LANES)
        first = None
        for mode in MODES:
            with pristine(base):
                ident = follow(base,folder,i,mode,worlds)
            first = first or ident
            if first!=ident:
                raise RuntimeError("Unmatched starting policies")
            _verify(base,locked)
            print("Complete",i,mode,round(perf_counter()-start,1),"s",flush=True)
    save(folder/"sealed.json",dict(parent=base.identity,seconds=perf_counter()-start))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--replicate",action="store_true",help="Use the other three sequences")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    run(load_base(args.base),args.output,offset=REPEATS if args.replicate else 0)
