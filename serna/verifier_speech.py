"""Sleep training for the verifier's token readout on separate observed text."""
from copy import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from .continual_language import _panel, _write, _fingerprint


def documents(tok, data=Path(".serna"), *, count=32, length=32):
    # Reserve the entire previous text pilot before selecting either split.
    _,_,train_ids,_,seen = _panel(data,tok,"train",16,length)
    _,_,test_ids,_,seen = _panel(data,tok,"validation",32,length,train_ids,seen)
    reserved = train_ids + test_ids
    train,_,practice,_,seen = _panel(data,tok,"train",count,length,reserved,seen)
    test,_,exam,_,_ = _panel(data,tok,"validation",count,length,reserved+practice,seen)
    return train, test, dict(reserved=reserved, train=practice, test=exam,
                             train_sha256=_fingerprint(train), test_sha256=_fingerprint(test))


def teach(verifier, pairs, *, epochs=6):
    """Only a residual correction to the token log odds receives gradients."""
    x, y = (torch.cat(parts).detach() for parts in zip(*pairs,strict=True))
    if (x.shape != (len(y),41) or not len(y) or not x.isfinite().all()
            or not ((y==0)|(y==1)).all() or epochs < 1):
        raise ValueError("Expected finite token observations and binary outcomes")
    rng = torch.Generator(device=x.device).manual_seed(576003)
    params = list(verifier.token.parameters())
    modes = [p.requires_grad for p in params]
    opt = torch.optim.AdamW(params,lr=.003,weight_decay=.01)
    try:
        verifier.token.requires_grad_(True)
        for _ in range(epochs):
            for ix in torch.randperm(len(y),generator=rng,device=x.device).split(64):
                loss = F.binary_cross_entropy_with_logits(verifier.token_logits(x[ix]), y[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                verifier.token_steps.add_(1)
    finally:
        opt.zero_grad(set_to_none=True)
        for p,mode in zip(params,modes,strict=True):
            p.requires_grad_(mode)


def calibrate(net, tok, *, data=Path(".serna")):
    """Evaluate on a fresh stream with a read-only verifier and no test gradients."""
    train, test, manifest = documents(tok,data)
    system = copy(net.encoder.system)
    system.optimizer = net.writer
    device = system.model.tokens.weight.device
    pairs = []
    _,_,prior = _write(system,train.to(device),net.verifier,training_pairs=pairs)
    teach(net.verifier,pairs)
    print("Token sleep completed", int(net.verifier.token_steps), flush=True)
    _,_,heldout = _write(system,test.to(device),net.verifier)
    return dict(documents=manifest, practice_before=prior, test=heldout,
                steps=int(net.verifier.token_steps))
