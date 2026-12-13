"""A fresh learner must choose what to reuse from the full relationship bank."""
from copy import deepcopy
from dataclasses import replace

import torch

from .transfer_exam import _isolated, _target, _measure, _paired
from .transfer_panels import panel


@torch.no_grad()
def automatic(base, seed=732185):
    net,table = base.net,base.table
    device = table.device
    original = net.transfer
    if original.count.item():
        raise ValueError("Start with a blank relation bank")
    # Build a source bank before sampling a single target. The source library
    # has neither the target's task IDs nor the matching relationships flagged.
    with _isolated(base):
        try:
            net.transfer = deepcopy(original)
            sources = panel(seed,24,exam=False,bits=net.bits)
            for i in range(0,24,8):
                block = slice(i,i+8)
                state = replace(net.empty(8),binding=None)
                x,y = sources.source_x[block].to(device),sources.source_y[block].to(device)
                for a,b in zip(x.split(8,1),y.split(8,1),strict=True):
                    state,_ = net.observe(state,a,b,table)
                net.transfer.remember(state)
            bank = net.transfer
            fixed = deepcopy(bank)
            for p in fixed.parameters():
                p.zero_()
            trained_count = int(bank.count.item())
            rows = []
            for k in range(4):
                # Only the fresh target is exposed. Ignore the paired source.
                target = panel(seed+10+k,10,exam=True,bits=net.bits)
                x,y,q = (v[:10].to(device) for v in
                         (target.target_x,target.target_y,target.queries))
                results = {}
                for name,ext in (("cold",original),("trained",bank),("fixed",fixed)):
                    net.transfer = ext
                    state = net.empty(10)
                    if (state.binding is None)!=(name=="cold"):
                        raise RuntimeError("Unexpected bank retrieval")
                    scores = _target(net,table,state,x,y,q)
                    results[name] = _measure(scores,target,10)
                rows.append(results)
            summary = dict(profiles=trained_count,seed=seed,targets=40,panels=rows)
            for name in ("cold","trained","fixed"):
                parts = [row[name] for row in rows]
                summary[name] = dict(early=sum(p["early"] for p in parts)/len(parts),
                    exact=[sum(v)/len(v) for v in zip(*(p["exact"] for p in parts))])
                print("Automatic",name,summary[name],flush=True)
            summary["paired"] = {}
            for baseline in ("cold","fixed"):
                pairs = [_paired(row,"trained",baseline) for row in rows]
                wins = sum(p["wins"] for p in pairs)
                losses = sum(p["losses"] for p in pairs)
                summary["paired"][baseline] = dict(wins=wins,losses=losses,
                                                     ties=summary["targets"]-wins-losses)
            return summary
        finally:
            net.transfer = original
