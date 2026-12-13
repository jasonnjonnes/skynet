"""Calibrate a recurrent verifier on a saved regional learner without editing that learner."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from .neural_verifier import NeuralVerifier
from .retention_probe import dump
from .verifier_checkpoint import load_learner, load_verifier, save_verifier
from .wide_ledger import PatchLedger
from .wide_plasticity import WidePatch
from .verifier_targets import targets
from .world_development import examples, practice, slow_predictions
from .world_value_exam import load_policy
from .world_value_train import open_core, restore


@torch.no_grad()
def evaluate(net, table, batch, batches, *, start=93150000):
    """Fixed observations. Neither probe grades nor support grades update the model."""
    scores, decisions, exact = [], [], []
    for idx in range(batches):
        x,y,q,t,_,clean = examples(start+idx,batch,net.bits,table.device,"mixed",checked=True)
        state = net.empty(batch)
        history = x[:,:0]
        for a,b in ((0,4),(4,5),(5,6),(6,7),(7,8),(20,24),(24,28)):
            visible = x[:,a:b]
            before = net.predict(state,q,table)
            old = slow_predictions(net,state,q,table)
            pred, sealed = net.predict_with_confidence(state,visible,table)
            state,_ = net.observe(state,visible,y[:,a:b],table)
            report = state.monitor.last
            after = net.predict(state,q,table)
            new = slow_predictions(net,state,q,table)
            pre, post = targets(before,after,old,new,t,visible,history,q)
            truth = (pred > 0).eq(clean[:,a:b]>0).float()
            scores.append(torch.stack([sealed.confidence, pred.abs().sigmoid(), truth,
                                       report.rates],-1).flatten(0,2))
            decisions.append(torch.cat(((pre-sealed.prospects).square().mean(1),
                                        (post-report.outlook).square()),1))
            history = torch.cat((history,visible),dim=1)
        exact.append(((after>0)==(t>0)).all(-1).float())
    confidence, raw, hit, rate = torch.cat(scores).unbind(-1)
    return dict(answers=len(hit), accuracy=float(hit.mean()), confidence=float(confidence.mean()),
                brier=float((confidence-hit).square().mean()), raw_brier=float((raw-hit).square().mean()),
                mean_rate=float(rate.mean()), min_rate=float(rate.min()), max_rate=float(rate.max()),
                probe_accuracy=float(torch.cat(exact).mean()),
                mse=dict(zip(("familiarity","uncertainty","learning_potential","update_gain",
                              "retention_risk","consolidation_value"),
                             torch.cat(decisions).mean(0).tolist())))


def fit(net, table, root, *, width, answer, updates, batch, batches):
    core = net.encoder.system.model
    device = table.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(773611)
        verifier = NeuralVerifier(core.verifier, width=width).to(device)
    verifier.answer.load_state_dict(answer, strict=True)
    net.verifier = verifier
    before = evaluate(net.eval(),table,batch,batches)
    opt = torch.optim.AdamW(verifier.parameters(), lr=.0003, weight_decay=.001)
    verifier.train()
    # Same 16 inputs, same order and same exposure for each capacity.
    fixed = torch.arange(4, device=device).expand(batch,-1)
    metrics = []
    start = monotonic()
    for i in range(updates):
        practice(net,opt,table,92600000+i,batch,replay=fixed,metrics=metrics)
        if i%8==7:
            print(width, i+1, metrics[-1], flush=True)
    elapsed = monotonic()-start
    output = root/f"verifier-{width}.safetensors"
    save_verifier(verifier,output)
    load_verifier(verifier,output,require_trained=True)
    after = evaluate(net.eval(),table,batch,batches)
    report = dict(parameters=sum(p.numel() for p in verifier.parameters()),
                  before=before,after=after,metrics=metrics,seconds=elapsed)
    dump(root/f"report-{width}.json",report)
    print(width,report["parameters"],"parameters",before["brier"],"->",after["brier"],flush=True)


def run(args):
    root, archive = args.store, args.source
    plan = json.loads((archive/"plan.json").read_text())
    if (not (archive/"locked.json").exists() or args.seed not in plan["seeds"]
            or not 0 < args.updates <= 10000 or args.batch < 2 or args.batch%2
            or args.batches < 1):
        raise ValueError("Use a completed run and positive, paired practice budgets")
    source = Path(plan["source"])
    origin = json.loads((source/"plan.json").read_text())
    root.mkdir(parents=True,exist_ok=False)
    widths = (128,1280)
    details = (dict(speech_from=str(args.speech_from)) if args.speech_from else
               dict(updates=args.updates,batch=args.batch,batches=args.batches,
                    widths=widths,confidence=str(args.confidence)))
    dump(root/"plan.json",dict(source=str(archive),seed=args.seed,**details))
    encoder = open_core(source,origin)
    core = encoder.system.model
    device = core.tokens.weight.device
    prior, extra = PatchLedger(), PatchLedger()
    try:
        net,_ = restore(encoder,source,origin,args.seed,prior)
        net.inquiry_value = load_policy(Path(plan["policies"]),args.seed,"ranked",device)
        for i in range(1,plan["cycles"]+1):
            patch = WidePatch.load(archive/f"edit-{args.seed}-loop-{i}.safetensors")
            patch.apply(core)
            extra.add(patch)
        extra.verify(core)
        load_learner(net,archive/f"learner-{args.seed}-loop-{plan['cycles']}.safetensors")
        net.eval().requires_grad_(False)
        if args.speech_from:
            from .verified_regional import checkpoint_tokenizer
            from .verifier_speech import calibrate
            from .wide_world_train import save_writer
            load_verifier(net.verifier,args.speech_from,require_trained=True)
            report = calibrate(net,checkpoint_tokenizer(Path(origin["checkpoint"])))
            print("Token confidence",report["test"],flush=True)
            dump(root/"speech.json",report)
            save_verifier(net.verifier,root/"verifier.safetensors")
            save_writer(root,f"learner-{args.seed}",net)
        else:
            table = encoder.refresh().cues
            answer = load_file(args.confidence)
            for width in widths:
                fit(net,table,root,width=width,answer=answer,updates=args.updates,
                    batch=args.batch,batches=args.batches)
        if args.language:
            from .continual_language import benchmark
            from .verified_regional import checkpoint_tokenizer
            tok = checkpoint_tokenizer(Path(origin["checkpoint"]))
            report = benchmark(encoder.system,tok,net.writer,verifier=net.verifier)
            dump(root/"language.json",report)
    finally:
        extra.restore(core)
        prior.restore(core)
    if not torch.equal(encoder.refresh().cues, encoder.base.cues):
        raise RuntimeError("Core encoding changed")
    dump(root/"complete.json",dict(restored=True,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source","store"):
        parser.add_argument("--"+flag,type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--confidence",type=Path,help="Initialize both sizes with the earlier confidence head")
    mode.add_argument("--speech-from",type=Path,help="Calibrate token confidence on the trained full verifier")
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--updates",type=int,default=32)
    parser.add_argument("--batch",type=int,default=24)
    parser.add_argument("--batches",type=int,default=4)
    parser.add_argument("--language",action="store_true")
    torch.set_num_threads(3)
    run(parser.parse_args())
