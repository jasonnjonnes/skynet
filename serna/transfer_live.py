"""Disposable integration exercise after the independently scored transfer exam."""
import torch

from .studio_regional import RegionalChat
from .transfer_panels import panel


def _fresh(base):
    prior = torch.cat([r["inputs"] for r in base.net.foundation.replay]).cpu()
    seed = 627003
    p = panel(seed,1,exam=False,bits=base.net.bits,exclude=prior)
    return seed,0,[v[:1].to(base.table.device) for v in (
        p.source_x,p.source_y,p.target_x,p.target_y,p.queries,p.original_truth,p.truth)]


def exercise(base):
    net,table = base.net,base.table
    module = net.transfer
    seed,row,(a,b,x,y,q,original,truth) = _fresh(base)

    def score(inputs,values,key):
        # Fresh stream for every score and no outcome feedback on the exam.
        state = net.empty(1)
        state,_ = net.observe(state,inputs[:,:8],values[:,:8],table)
        pred = net.predict(state,q,table)
        return int(((pred>0)==(key>0)).all(-1).sum())

    with torch.no_grad():
        chat = RegionalChat(base)
        _,live = chat.complete("Ice melts into water.",None,max_tokens=0)
        restored = chat.restore(chat.snapshot(live))
        if not torch.equal(restored.native.pathways,live.native.pathways):
            raise RuntimeError("A resumed conversation lost its fine group connections")
        fresh = chat.resume(None,chat.consolidated(live))
        if fresh.native.pathways.any() or fresh.native.path_trace.any():
            raise RuntimeError("Episode-only group paths crossed a chat reset")
        status = dict(seed=seed,row=row,questions=q.size(1),
                      chat_connections=int(live.native.pathways.count_nonzero()))
        status["source_commit"] = base.learn(a[:,:16],b[:,:16],a[:,16:],b[:,16:])
        initial = net.empty(1)
        if initial.binding is None or initial.memory.fast.any() or initial.native.pathways.any():
            raise RuntimeError("A fresh task did not isolate the source lesson")
        state,_ = net.observe(initial,x[:,:8],y[:,:8],table)
        status.update(profiles=int(module.count.item()),
                      max_gain=float(state.binding.gain.max()),
                      source_before=score(a,b,original),target_before=score(x,y,truth))
        status["target_commit"] = base.learn(x[:,:8],y[:,:8],x[:,8:],y[:,8:])
        status.update(source_after=score(a,b,original),target_after=score(x,y,truth))
        print("Committed test pair",status,flush=True)
    prior = {k:v.clone() for k,v in module.named_parameters()}
    count = int(module.count.item())
    stats = (status["target_commit"].get("sleep") or base.sleep())
    changed = sum(int((v!=prior[k]).sum()) for k,v in module.named_parameters())
    status.update(cycle=stats["cycle"],practice=stats["transfer_practice"],
                  edited=stats["edited"],changed=changed,committed=count)
    if not changed or not stats["transfer_practice"]["replayed_pair"] or int(module.count)!=count:
        raise RuntimeError("Expected distinct committed roles and active cross-lesson sleep")
    with torch.no_grad():
        status.update(source_after_sleep=score(a,b,original),target_after_sleep=score(x,y,truth))
    return status
