"""Read-only grading of the two uncapped studies and their capped references."""
from dataclasses import replace
import json
from math import exp

import torch
from safetensors.torch import load_file, save_file

from .continual_language import _speech_start
from .group_grading import _evaluate, _score, _study, summary
from .group_study import restore
from .pathway_lessons import lessons
from .uncapped_study import pristine, save


@torch.no_grad()
def score_stage(base,folder):
    """Complete one comparison before resetting for the next objective."""
    for name in ("base","connected"):
        with pristine(base):
            restore(base,folder,name)
            if not base.net.writer.uncapped:
                raise RuntimeError("Uncapped test requires the new rule")
            def cache(slow):
                # This snapshot contains study observations only. No labels,
                # hidden states, choices or task hints from any evaluation.
                path = folder/(name+"-source.safetensors")
                if path.exists():
                    raise FileExistsError(path)
                save_file({"fast":slow.cpu().contiguous()},path)
            report = _evaluate(base,name,source_snapshot=cache)
            save(folder/(name+"-scores.json"),report)
            print(folder.name,name,report["summary"]["source_plumbing"],flush=True)


def _describe(rows):
    data = summary(rows)
    loss = [v for row in rows for v in row["nll"]]
    margin = [v for row in rows for v in row["margin"]]
    odds = [(exp(-l),exp(-l-m)) for l,m in zip(loss,margin,strict=True)]
    data["gold_probability"] = sum(x[0] for x in odds)/len(odds)
    data["opposite_probability"] = sum(x[1] for x in odds)/len(odds)
    data["mean_bias"] = sum(abs(x-y) for x,y in zip(margin[::2],margin[1::2]))/len(margin)
    data["mean_context_shift"] = sum(abs(x+y) for x,y in zip(margin[::2],margin[1::2]))/len(margin)
    return data


@torch.no_grad()
def _extra(base,folder,name,exam,*,original):
    # Capped reference weights were sealed in the earlier experiment.
    # Recreate their source reading. For the new arms use the exact snapshot.
    with pristine(base):
        restore(base,folder,name)
        if base.net.writer.uncapped == original:
            raise RuntimeError("Incorrect comparison mode")
        slow = _speech_start(base.system)
        if original:
            for item in lessons("train"):
                slow = _study(base,item.text,slow)
        else:
            matrix = load_file(folder/(name+"-source.safetensors"))["fast"].to(slow.fast)
            if matrix.shape!=slow.fast.shape or not matrix.isfinite().all():
                raise ValueError("Invalid study memory")
            slow = replace(slow,fast=matrix,slow=matrix.clone())
        cold = [_score(base,item,None) for item in exam]
        source = [_score(base,item,slow) for item in exam]
        return dict(cold=cold,source=source)


def audit(base,folder,reference):
    """Open the second panel once all conditions have finished training."""
    from .pathway_audit import lessons as audit_lessons
    exam = audit_lessons()
    results = {}
    for label,root in (("capped",reference),("token",folder/"token"),("paired",folder/"paired")):
        results[label] = {}
        for name in ("base","connected"):
            prior = json.loads((root/(name+"-scores.json")).read_text())["rows"]
            extra = _extra(base,root,name,exam,original=label=="capped")
            save(folder/(label+"-"+name+"-audit.json"),extra)
            data = results[label][name] = {k:_describe(rows) for k,rows in prior.items()}
            for k,rows in extra.items():
                data["audit_"+k] = _describe(rows)
            for k in ("source","studied"):
                data[k+"_plumbing"] = _describe([r for r in prior[k] if r["domain"].startswith("plumbing")])
            data["audit_plumbing"] = _describe([r for r in extra["source"] if r["domain"].startswith("plumbing")])
            print("Fresh audit",label,name,data["audit_source"],flush=True)
    save(folder/"comparison.json",results)
    return results
