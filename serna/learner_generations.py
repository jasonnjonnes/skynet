"""Train successive writer-only generations. No exams are opened in this stage."""
from argparse import ArgumentParser
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from .base import load_base
from .learner_worlds import panel
from .pathway_exam import _arm
from .relay_exam import _restart
from .uncapped_study import pristine, save, fingerprint

MODES = ("loop","static","shuffled","fixed")


@dataclass(frozen=True)
class Config:
    width: int = 2048
    generations: int = 3
    steps: int = 3
    seeds: int = 3
    practice_n: int = 4
    exam_n: int = 8
    seed: int = 212723
    lr: float = .0007
    uncapped: bool = True

    def __post_init__(self):
        if (min(self.width,self.generations,self.steps,self.seeds,self.practice_n,self.exam_n)<1
                or not 0<self.lr<=1):
            raise ValueError("Invalid size, budget or learning rate")


def key(cfg,index,*parts):
    raw = json.dumps([cfg.seed,index,*parts]).encode()
    return int.from_bytes(sha256(raw).digest()[:4],"big")


def branch(base,width,cfg,index):
    if cfg.uncapped:
        base.remove_plasticity_ceiling()
    if width:
        base.expand_writer(width,seed=key(cfg,index,"expansion"))
    return base.net.writer


def _versions(base):
    return [(p,p._version) for m in (base.net,base.core)
            for p in (*m.parameters(),*m.buffers())]


def _verify(base,versions):
    base._check()
    if any(p._version!=v for p,v in versions):
        raise RuntimeError("Unexpected parent change")


def publish(writer,folder,g):
    # No optimizer, profiles, memory matrices, examples or cached states.
    path = folder/f"writer-{g}.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file({k:p.detach().cpu().contiguous() for k,p in writer.named_parameters()},path)
    return sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def transplant(writer,path,digest):
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Writer snapshot checksum mismatch")
    values = load_file(path)
    current = dict(writer.named_parameters())
    if (values.keys()!=current.keys() or any(v.shape!=current[k].shape or
            v.dtype!=current[k].dtype or not v.isfinite().all() for k,v in values.items())):
        raise ValueError("Invalid writer-only transplant")
    for k,p in current.items():
        p.copy_(values[k])


@contextmanager
def collector(base,policy):
    prior = base.net.writer
    try:
        base.net.writer = base.core.native_writer = base.system.optimizer = policy
        yield
    finally:
        base.net.writer = base.core.native_writer = base.system.optimizer = prior


@torch.no_grad()
def collect(net,table,x,y):
    """Eight observations from all sixteen settings, with no answer preview."""
    state = net.empty(len(x))
    taken = torch.zeros(x.shape[:2],dtype=torch.bool,device=x.device)
    rows = torch.arange(len(x),device=x.device)[:,None]
    selected = []
    for _ in range(4):
        _,values = net.options(state,x,table)
        if not values.isfinite().all():
            raise FloatingPointError("Invalid inquiry scores")
        ids = values.masked_fill(taken,-torch.inf).topk(2,dim=1).indices
        selected.append(ids)
        taken.scatter_(1,ids,True)
        state,_ = net.observe(state,x[rows,ids],y[rows,ids],table)
    return torch.cat(selected,1)


def replay(net, table, x, y, q):
    """No access to outcomes of the later queries in this forward pass."""
    state = net.empty(len(x))
    probes = []
    for i in range(0,8,2):
        state,_ = net.observe(state,x[:,i:i+2],y[:,i:i+2],table)
        if i in (0,2,6):
            probes.append(net.predict(state,q,table))
    # A fresh session at zero observations uses the core prior exclusively.
    # Score the actual stored edits separately with the local readout.
    clean = _restart(net,state.memory.slow)
    probes.append(net.predict(clean,q,table,core=False))
    return torch.stack(probes,1)


def step(base,policy,opt,p,mode,seed):
    net,table = base.net,base.table
    x,y,q = (v.to(table.device) for v in (p.x,p.y,p.q))
    with collector(base,policy):
        ids = collect(net,table,x,y)
    rows = torch.arange(len(x),device=x.device)[:,None]
    opt.zero_grad(set_to_none=True)
    scores = replay(net,table,x[rows,ids],y[rows,ids],q)
    labels = p.truth
    if mode=="shuffled":
        # Permute the delayed feedback within each world. Keep the entire
        # joint distribution of effects and all eight observed states intact.
        rng = torch.Generator().manual_seed(seed)
        order = torch.rand(labels.shape[:2],generator=rng).argsort(1)
        labels = labels[torch.arange(len(labels))[:,None],order]
    loss = F.softplus(-scores*labels.to(scores)[:,None]).mean()
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite practice loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.writer.parameters(),1.,error_if_nonfinite=True)
    if not norm.item():
        raise RuntimeError("No usable writer gradient")
    hidden = None
    if net.writer.expansion is not None:
        hidden = float(net.writer.expansion.layers[0].weight.grad.norm())
    opt.step()
    return dict(selected=ids.cpu().tolist(),loss=float(loss.detach()),
                norm=float(norm),first_layer_norm=hidden)


def lineage(base,folder,cfg,index,width,mode):
    folder.mkdir()
    w = branch(base,width,cfg,index)
    initial = deepcopy(w).eval().requires_grad_(False)
    initial_id = fingerprint(w)
    history = []
    snapshots = [publish(w,folder,0)]
    with _arm(base,False,True):
        for g in range(1,cfg.generations+1):
            # Recursion through parameters only. Optimizer history is reset.
            start = perf_counter()
            policy = deepcopy(initial if mode=="static" else w).eval().requires_grad_(False)
            opt = torch.optim.AdamW(w.parameters(),lr=cfg.lr,weight_decay=0.)
            w.requires_grad_(True)
            records = []
            for t in range(cfg.steps):
                batch = panel(key(cfg,index,"practice",g,t),cfg.practice_n,exam=False)
                records.append(step(base,policy,opt,batch,mode,key(cfg,index,"feedback",g,t)))
            opt.zero_grad(set_to_none=True)
            w.requires_grad_(False)
            if any(not t.isfinite().all() for t in w.parameters()):
                raise FloatingPointError("Bad writer update")
            if any(not torch.equal(a,b) for a,b in zip(w.buffers(),initial.buffers(),strict=True)):
                raise RuntimeError("A task-specific profile changed")
            count = sum(int((a!=b).sum()) for a,b in zip(w.parameters(),initial.parameters(),strict=True))
            if not count:
                raise RuntimeError("No change in sleep candidate")
            if mode=="fixed":
                # Charge the identical practice and backprop budget, discard
                # the shadow candidate, then reuse the sealed original blob.
                w.load_state_dict(initial.state_dict())
                if fingerprint(w)!=initial_id:
                    raise RuntimeError("Failed to restore fixed control")
                snapshots.append(snapshots[0])
            else:
                snapshots.append(publish(w,folder,g))
            history.append(dict(generation=g,steps=records,candidate_changed=count,
                                seconds=perf_counter()-start))
            del policy,opt
    base._check()
    info = dict(parent=base.identity,mode=mode,width=width,index=index,initial=initial_id,
                count=sum(t.numel() for t in w.parameters()),hashes=snapshots,history=history)
    save(folder/"training.json",info)
    return info


def train(base,folder,cfg):
    base._check()
    if base.net.bits!=12 or base.net.writer.expansion is not None:
        raise ValueError("Start from the unexpanded twelve-sensor parent")
    folder.mkdir(exist_ok=False,parents=True)
    versions = _versions(base)
    plan = dict(parent=base.identity,config=asdict(cfg),modes=MODES,
                primary="mean active accuracy after 1,2,4,8 readings on three unseen families",
                contrasts=["generation zero","fixed","static","shuffled","width"])
    save(folder/"plan.json",plan)
    begin = perf_counter()
    for i in range(cfg.seeds):
        for width in (0,cfg.width):
            initial = None
            for mode in MODES:
                path = folder/f"{i}-{width}-{mode}"
                with pristine(base):
                    info = lineage(base,path,cfg,i,width,mode)
                _verify(base,versions)
                initial = initial or info["initial"]
                if info["initial"]!=initial:
                    raise RuntimeError("Arms initialized differently")
                print(path.name,info["count"],"parameters, changed",
                      info["history"][-1]["candidate_changed"],round(perf_counter()-begin,1),"s",flush=True)
    save(folder/"sealed.json",dict(parent=base.identity,seconds=perf_counter()-begin))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    for name in ("width","generations","steps","seeds","practice_n","exam_n","seed"):
        parser.add_argument("--"+name.replace("_","-"),type=int,default=getattr(Config,name))
    parser.add_argument("--lr",type=float,default=Config.lr)
    parser.add_argument("--capped",action="store_true")
    args = vars(parser.parse_args())
    folder,root = args.pop("output"),args.pop("base")
    args["uncapped"] = not args.pop("capped")
    torch.set_num_threads(3)
    torch.manual_seed(51981)
    torch.use_deterministic_algorithms(True,warn_only=True)
    base = load_base(root)
    train(base,folder,Config(**args))
    from .learner_exam import examine
    examine(base,folder)
    from .learner_report import report
    report(folder)


if __name__=="__main__":
    main()
