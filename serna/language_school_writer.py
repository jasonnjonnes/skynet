"""Gradient-free English lessons on Serena's native token, regional and GLU weights.

A forecast is made from the prefix. Training then reads the teacher's complete
continuation causally. Each local direction is proposed by the shared writer.
Backpropagation is confined to replay of the writer and verifier in sleep().
"""
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from .custom import Event, REGIONS
from .language import _precision
from .continual_language import _signals
from .verification import evidence
from .verifier_speech import teach

R = len(REGIONS)


@dataclass
class Trace:
    table: torch.Tensor
    hidden: torch.Tensor
    target: torch.Tensor
    confidence: torch.Tensor
    rates: torch.Tensor
    emphasis: torch.Tensor
    features: torch.Tensor
    hits: torch.Tensor


def normalize(x):
    return (F.normalize(x.float(), dim=-1) * x.shape[-1]**.5).tanh()


def lexical(writer, table, hidden, target, confidence):
    """Propose actual tied readout rows from the positive and competing responses.

    This very same function is differentiated in sleep. Repeated token IDs
    accumulate their evidence before the single commit to the shared table.
    """
    with torch.no_grad():
        scores = hidden @ table.T
        probabilities = scores.softmax(-1)
        predicted = scores.argmax(-1)
        rows = torch.arange(len(target), device=target.device)
        p = probabilities[rows, target]
        others = scores.scatter(1,target[:,None],-torch.inf)
        # Distribute competing credit across every alternative. Giving all
        # credit to the top rival over-penalizes common forms and lets the
        # remaining incorrect answers escape competition.
        address = (-others.softmax(-1)).scatter(1,target[:,None],1.)
        observation = torch.stack((1-p,p-1),1)
        correct = (predicted==target).float()
        cue = normalize(hidden)
        # Credit belongs to the response made before feedback. The observed
        # label only locates that original trace among the two edited rows.
        trace = torch.stack((correct,1-correct),1)[...,None]*cue[:,None]
    state = writer.empty(len(target), 2, hidden.size(1))
    trial, decision = writer(state, cue, observation)
    trial = writer.feedback(trial, (correct-confidence)[:,None], trace=trace)
    return state, writer.consolidate(trial,decision), decision, address


def merge(table, synapses, address, rates, emphasis):
    delta = synapses * (rates*emphasis)[:,None,None]
    correction = address.T @ ((delta[:,0]-delta[:,1])*.5)
    # Scale together to preserve balanced competition across words.
    return correction * (.24 / (correction.abs().amax()*.24/.00008).clamp_min(1.))


def observed_log(table, hidden, target):
    return (hidden @ table.T).log_softmax(-1).gather(1,target[:,None])


@torch.no_grad()
def update_groups(block, region_input, firing, drive, *, count=24):
    """Bind a local correction to active GLU paths, in the original packed storage.

    Pick neurons by their witnessed activity, using the first of the two
    exchanges. Presynaptic and postsynaptic associations share the same
    projection change. No chain-rule signal propagates to another block.
    """
    groups = firing.shape[-1]
    up, down = block.bank_in, block.bank_out
    n, h, d = len(up), down.size(-1), down.size(1)
    if n != R*groups or up.shape != (n,2*h,d):
        raise ValueError("Unexpected packed region dimensions")
    inputs = region_input.repeat_interleave(groups,dim=0)
    scores = torch.bmm(up,inputs.to(up)[...,None]).squeeze(-1).float()
    features = F.glu(scores, dim=-1)
    index = features.abs().topk(min(h,count),-1).indices
    response = normalize(features.gather(1,index))
    group = torch.arange(n,device=index.device)[:,None]
    active = firing.flatten()[:,None,None]
    output = drive.repeat_interleave(groups,dim=0)
    old = down.transpose(1,2)[group,index]
    # A silent group gets no update. The same local postsynaptic signal
    # determines which coactive value and gate connections to strengthen.
    direction = F.normalize(output,dim=-1)
    alignment = (F.normalize(old.float(),dim=-1)*direction[:,None]).sum(-1)
    magnitude = output.norm(dim=-1)[:,None,None].clamp_max(.002)
    incoming = normalize(inputs)[:,None] * (alignment*response)[...,None] * magnitude
    outgoing = response[...,None]*output[:,None]
    counts, norms = [], []
    for weight,offset,change in ((up,0,incoming),(up,h,incoming*response[...,None]),
                                 (down.transpose(1,2),0,outgoing)):
        before = weight[group,index+offset]
        after = (before.float()+(change*active).clamp(-.0004,.0004)).to(before)
        weight[group,index+offset] = after
        counts.append((before!=after).sum((1,2)))
        norms.append((before.float()-after.float()).abs().amax())
    return torch.stack(counts).sum(0).reshape(R,groups),torch.stack(norms).amax()


@torch.no_grad()
def regional(base, layer, mixed, region_input, activity, hidden, logits, target,
             confidence, rates, indices):
    block = base.core.blocks[layer]
    writer = base.net.writer
    table = base.core.tokens.weight[:base.system.vocabulary]
    d = mixed.size(-1)//R
    # Keep the full regional width. A distinct local pre-synaptic pattern is
    # recorded at each layer. The common target is a signed speech residual.
    x = normalize(mixed[indices].reshape(-1,R,d))
    mismatch = table[target[indices]].float()-logits[indices].softmax(-1) @ table.float()
    y = normalize(mismatch.reshape(-1,R,d))
    post = normalize(hidden[indices].reshape(-1,R,d))
    correct = logits[indices].argmax(-1).eq(target[indices]).float()
    signed = correct-confidence[indices]
    mem = writer.empty(R,d,d)
    for j in range(len(indices)):
        proposal,decision = writer.observe(mem,x[j],y[j])
        tag = post[j,:,:,None]*x[j,:,None,:]
        proposal = writer.feedback(proposal,signed[j].expand(R,1),trace=tag)
        proposal = writer.consolidate(proposal,decision)
        rate = rates[indices[j]]
        mem = replace(proposal, fast=torch.lerp(mem.fast,proposal.fast,rate),
                      slow=torch.lerp(mem.slow,proposal.slow,rate))
    # Each turn visits a different layer. Only a projection's corresponding
    # regional tiles receive this local rule. No copy of the skill banks.
    update = (.009*mem.slow).clamp(-.00006,.00006)
    w = block.output.weight.view(R,d,R,d).diagonal(dim1=0,dim2=2).permute(2,0,1)
    before = w.clone()
    w.add_(update.to(w))
    # Use the actual rounded correction at the most surprising target.
    drive = torch.bmm((w-before).float(),x[0,:,:,None]).squeeze(-1)
    k = indices[0]
    groups,maximum = update_groups(block,region_input[k],activity[k],drive)
    return (before!=w).sum((1,2)), groups, torch.maximum(maximum,(w-before).abs().amax())


class Classroom:
    def __init__(self,base):
        self.base = base
        self.core,self.writer,self.verifier = base.core,base.net.writer,base.net.verifier
        if self.writer is not self.core.native_writer or not all(b.batched for b in self.core.blocks):
            raise ValueError("Expected Serena with her native packed regional writer")
        self.table = self.core.tokens.weight[:base.system.vocabulary]
        self.reset()
        self.optimizer = torch.optim.AdamW(self.writer.parameters(),lr=.00008,weight_decay=0.)

    def reset(self):
        self.monitor = self.verifier.initial(1)
        self.counts = self.table.new_zeros(1,len(self.table))

    @torch.no_grad()
    def lesson(self, ids, start, stop, index, *, response_ok=None):
        """ids includes BOS. [start,stop) indexes answer tokens in ids."""
        if not 1 <= start < stop <= len(ids):
            raise ValueError("Missing teacher answer")
        core = self.core
        layer = index % len(core.blocks)
        block = core.blocks[layer]
        captured = {}
        def residual(_,args):
            captured["residual"] = args[0].detach()
        def response(_,args,out):
            captured["pre"] = args[0].detach()
            captured["mixed"] = captured["residual"]+out.detach()
        h1 = block.register_forward_pre_hook(residual)
        h2 = block.output.register_forward_hook(response)
        try:
            with _precision(ids.device):
                step = core.observe(ids[None,:-1],ids.new_full((1,),Event.SPEECH),core.initial_state(1),
                                    handoff="direct",update_memory=False)
        finally:
            h1.remove()
            h2.remove()
        return self.correct(step.hidden[0].float(), step.activity[0,:,layer,0], captured,
                            ids[1:], start-1, stop-1, layer, response_ok=response_ok)

    @torch.no_grad()
    def correct(self, hidden, activity, captured, target, start, stop, layer, *, response_ok=None):
        """Apply the same local rule to causal passage or live conversation features.

        Here [start, stop) indexes the predictions, with any BOS already removed.
        """
        verifier = self.verifier
        logits = hidden @ self.table.T
        regions = hidden.view(len(hidden),R,4,-1).mean(-1).flatten(1)
        signals,predicted = _signals(logits,logits,self.counts.expand(len(hidden),-1))
        forecast = verifier.predict(self.monitor.expand(len(hidden),-1),signals,regions,speech=True)
        confidence = forecast.confidence.flatten()
        # Each prediction above is causal. Only now compare it with the next
        # token, including all tokens of the teacher's correction and reason.
        hits = predicted.flatten().eq(target).float()
        mask = torch.arange(len(target),device=target.device)
        answer = (mask>=start)&(mask<stop)
        # A full response was generated without seeing its correction on
        # oral exercises. A mistake receives more practice than a success.
        emphasis = torch.where(answer, .55 if response_ok is True else 1., .25)
        prior,proposal,decision,addresses = lexical(self.writer,self.table,hidden,target,confidence)
        old = observed_log(self.table,hidden,target)
        trial,slow = [self.table+merge(self.table,s,addresses,torch.ones_like(hits),emphasis)
                      for s in (proposal.fast,proposal.slow)]
        # Feed the verifier a lesson-level comparison of actual readout scores.
        # Pool answer-independent forecast features over tokens.
        from .neural_verifier import Prediction
        aggregate = Prediction(forecast.answer_logits.reshape(1,-1,1),
                               forecast.prospect_logits.reshape(1,-1,3),
                               forecast.summary.mean(0,keepdim=True))
        facts = evidence(prior,proposal,old.T,observed_log(trial,hidden,target).T,
                         old.T,observed_log(slow,hidden,target).T,variable=True)
        result = verifier.assess(self.monitor,aggregate,hits.view(1,-1,1),
                                  regions.mean(0,keepdim=True),facts,
                                  writer_gain=decision.expected_gain.mean().view(1))
        self.monitor = result.hidden
        rates = result.rates.flatten().expand_as(hits)
        self.counts.scatter_add_(1,target[None],torch.ones_like(hits)[None])
        change = merge(self.table,proposal.slow,addresses,rates,emphasis)
        surprise = -old.flatten()*emphasis
        chosen = surprise.topk(min(len(surprise),4)).indices
        local = captured["mixed"][0].reshape(len(hidden),R,-1)
        regional_counts,groups,peak = regional(
            self.base,layer,captured["pre"][0],F.layer_norm(local,(local.shape[-1],)),
            activity,hidden,logits,target,confidence,rates,chosen)
        after = self.table+change
        changed = (self.table!=after).sum()
        trace = Trace(self.table.detach().clone(),hidden,target,confidence,rates,emphasis,
                      forecast.token_features.flatten(0,2),hits)
        self.table.copy_(after)
        values = torch.stack((old[answer].mean().neg(),hits[answer].mean(),confidence[answer].mean(),
                              rates[0],peak,change.abs().amax(),changed.float()))
        if not values.isfinite().all():
            raise FloatingPointError("Nonfinite native lesson")
        nll,accuracy,certainty,rate,largest,lexical_peak,token_changes = values.tolist()
        report = dict(layer=layer, tokens=len(target),answer_tokens=stop-start,answer_loss=nll,
                      answer_accuracy=accuracy,confidence=certainty,rate=rate,
                      token_changes=int(token_changes),projection=regional_counts.tolist(),
                      groups=groups.tolist(),peak=largest,token_peak=lexical_peak)
        return report,trace

    @torch.enable_grad()
    def sleep(self, support, later):
        """Credit earlier lexical decisions on a different, already witnessed lesson."""
        if support is later:
            raise ValueError("Writer practice needs a later lesson")
        writer = self.writer
        self.optimizer.zero_grad(set_to_none=True)
        # The later teacher answer was still unknown at the support boundary.
        table = support.table
        before = [p.detach().clone() for p in writer.parameters()]
        head = [p.detach().clone() for p in self.verifier.token.parameters()]
        writer.requires_grad_(True)
        try:
            _,proposal,_,indices = lexical(writer,table,support.hidden,support.target,support.confidence)
            proposed = merge(table,proposal.slow,indices,support.rates,support.emphasis)
            error = -observed_log(table+proposed,later.hidden,later.target).mean()
            raw = -observed_log(table,later.hidden,later.target).mean()
            if not error.isfinite():
                raise FloatingPointError("Nonfinite delayed language objective")
            error.backward()
            norm = torch.nn.utils.clip_grad_norm_(writer.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            writer.requires_grad_(False)
        teach(self.verifier,[(item.features,item.hits) for item in (support,later)],epochs=2)
        def changes(module,prior):
            params = list(module.parameters())
            if not torch.stack([p.isfinite().all() for p in params]).all():
                raise FloatingPointError("Nonfinite replay")
            return int(torch.stack([(p!=q).sum() for p,q in zip(params,prior,strict=True)]).sum())
        return dict(writer_changed=changes(writer,before),verifier_changed=changes(self.verifier.token,head),
                    before_loss=float(raw),candidate_loss=float(error.detach()),norm=float(norm))
