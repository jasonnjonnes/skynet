"""Offline language backpropagation through regional state, memory and revisions."""
from contextlib import nullcontext
from dataclasses import replace
import math

import torch
from torch.nn import functional as F

from .custom import Event, is_writer_parameter
from .learning import LanguageUpdate
from .reasoning import reasoning_loss
from .situation import Turn


def detached(state):
    return replace(state, **{k: v.detach() for k, v in vars(state).items() if v is not None})


def paired_loss(scores):
    """Mean log probabilities [world, reply]. The diagonal is correct.

    Compare each reply against itself under reversed histories, cancelling
    frequency and length preferences shared by the two histories.
    """
    good = scores.diagonal()
    return -good.mean() + F.softplus(scores.flip(0).diagonal() - good).mean()


class Development:
    def __init__(self, base, *, lr=5.e-5, groups=4, interval=4, chunk=96):
        self.base = base
        self.core = base.core
        self.device = self.core.tokens.weight.device
        self.vocab = base.system.vocabulary
        self.pad = base.tokenizer.token_to_id("<pad>")
        self.chunk = chunk
        self.lr = lr
        self.engine = e = LanguageUpdate(self.core,lr,groups=groups,interval=interval,
            vocabulary=self.vocab,token_limit=chunk,sleep_every=0,event_length=chunk,
            fused_adam=self.device.type=="cuda",fused_scan=False)
        # The normal language path omits the native memory circuit. Train
        # those projections and gates on downstream answer losses too.
        self.extra = [p for k,p in self.core.named_parameters()
                      if is_writer_parameter(k) or k.startswith("observe_projection.")]
        for p in self.extra:
            p.data = p.data.float()
            p.requires_grad_(True)
        e.optimized.extend(self.extra)
        e.optimizer.add_param_group(dict(params=self.extra))
        # The full vocabulary is a storage owner. Only its active prefix
        # participates in the computation and holds optimizer moments.
        self.full = self.core.tokens
        self.resume()

    def resume(self):
        self.core.train()
        self.engine.trainable(True)
        for p in self.extra:
            p.requires_grad_(True)
        if self.engine.active_tokens is not None:
            self.core.tokens = self.engine.active_tokens
        self.core.native_writer.eval()
        self.core.verifier.eval()

    def pause(self):
        e = self.engine
        e.optimizer.zero_grad(set_to_none=True)
        e.trainable(False)
        self.core.tokens = self.full
        self.core.eval().requires_grad_(False)

    def close(self):
        self.pause()
        for block in self.core.blocks:
            block.credit = None
            block.plastic_indices = ()

    def _ids(self, row):
        return torch.tensor(row, device=self.device, dtype=torch.long)

    def _observe(self, x, state, *, event=Event.SPEECH, write=False, **kw):
        return self.core.observe(x, x.new_full((len(x),),event), state, update_memory=write, **kw)

    def _cost(self, step, target, *, review=True):
        logits = self.core.speech_logits(step.hidden, self.vocab).float()
        loss = F.cross_entropy(logits.transpose(1,2),target,ignore_index=self.pad,reduction="none")
        if review:
            aux = reasoning_loss(step.reasoning,self.core.speech_logits,target,
                                 vocabulary=self.vocab,ignore_index=self.pad)
            aux = aux + .02*step.routing_loss
            with torch.no_grad():
                mask = target.ne(self.pad)
                self.depth += torch.stack([(step.reasoning.depth.eq(i) & mask).sum()
                                           for i in range(len(self.depth))])
        else:
            aux = loss.new_zeros(())
        return loss, aux

    def _prefix(self, ids, state, *, prose=False, truncate=False):
        """Truncated backpropagation only between long chunks. No prefix labels are dropped."""
        total = len(ids)-1
        if total < 1:
            raise ValueError("Empty language observation")
        cost = 0.
        for start in range(0,total,self.chunk):
            stop = min(total,start+self.chunk)
            x = ids[start:stop][None]
            target = ids[start+1:stop+1][None]
            step = self._observe(x,state,write=True)
            loss, aux = self._cost(step,target)
            weight = (1. if prose else .15)*(stop-start)/total
            part = weight*(loss.mean()+aux)
            state = step.state
            if stop < total and (prose or truncate):
                # A fresh autocast cache is needed for the next backward.
                # This branch is entered only before any retained question graph.
                part.backward()
                torch.clear_autocast_cache()
                state = detached(state)
                self.partial += float(part.detach())
            else:
                cost = cost + part
        return state, cost

    def _message(self, row, state, *, truncate=False):
        ids = self._ids(row)
        state, loss = self._prefix(ids,state,truncate=truncate)
        turn = Turn(self.core,ids[1:],state)
        step = self._observe(ids[-1:].view(1,1),state,event=Event.MESSAGE,turn=turn)
        return turn.bind(step), loss

    def _replies(self, step, answers):
        # Candidate strings are only teacher targets on independent causal
        # branches after the observed question. Only the gold trains exits.
        n = len(answers)
        width = max(map(len,answers))
        targets = self._ids([list(a)+[self.pad]*(width-len(a)) for a in answers])
        _, aux = self._cost(step,targets[:1,:1])
        initial = self.core.speech_logits(step.hidden[:, -1], self.vocab).float()
        logp = initial.log_softmax(-1).expand(n,-1).gather(1,targets[:,:1])
        if width > 1:
            state = step.state.repeat_pairs() if n==2 else step.state
            rest = self._observe(targets[:,:-1],state,valid=targets[:,:-1].ne(self.pad))
            # No supervised foil loss on alternate drafts or the exit classifier.
            gold = targets[:,1:].clone()
            gold[1:] = self.pad
            _, extra = self._cost(rest,gold)
            aux = (aux + extra*(len(answers[0])-1))/len(answers[0])
            logits = self.core.speech_logits(rest.hidden,self.vocab).float()
            logp = torch.cat((logp, logits.log_softmax(-1).gather(2,targets[:,1:,None]).squeeze(2)),1)
        mask = targets.ne(self.pad)
        # Exclude EOS from the contrast, include it for ordinary generation.
        content = mask & targets.ne(self.base.tokenizer.token_to_id("<eos>"))
        scores = (logp*content).sum(-1)/content.sum(-1).clamp_min(1)
        nll = -(logp[0]*mask[0]).sum()/len(answers[0])
        return scores,nll,aux

    def _pairs(self, lesson, separate):
        scores, costs = [], []
        for i, (q,a) in enumerate(zip(lesson.questions,lesson.answers,strict=True)):
            state = self.core.initial_state(1)
            turns = lesson.turns[i] if separate else (q,)
            prefix = 0.
            for row in turns:
                step, loss = self._message(row,state)
                prefix = prefix+loss
                state = step.state
            score, nll, review = self._replies(step,(a,lesson.answers[1-i]))
            scores.append(score if i==0 else score.flip(0))
            costs.append(prefix/len(turns)+review+.25*nll)
        matrix = torch.stack(scores)
        self.shift = float((matrix.diagonal()-matrix.flip(0).diagonal()).mean().detach())
        return paired_loss(matrix)+torch.stack(costs).mean()

    def _exercise(self, lesson, separate):
        if lesson.turns:
            return self._pairs(lesson,separate)
        state = self.core.initial_state(1)
        if not lesson.questions:
            return self._prefix(self._ids(lesson.context), state, prose=True)[1]
        context = 0.
        if len(lesson.context)>1:
            evidence, context = self._message(lesson.context,state,truncate=True)
            state = evidence.state
        costs = []
        for q, a in zip(lesson.questions,lesson.answers,strict=True):
            # Every question branches from the SAME immutable passage state.
            step, prompt = self._message(q,state)
            _, nll, review = self._replies(step,(a,))
            costs.append(prompt+nll+review)
        return context + torch.stack(costs).mean()

    def step(self, lesson, *, progress=0., separate=True):
        e = self.engine
        self.depth = torch.zeros(self.core.reasoner.limit+1, device=self.device, dtype=torch.long)
        self.shift = None
        self.partial = 0.
        factor = min(1.,(e.steps+1)/24) * (.25 + .75*math.cos(math.pi*.5*progress)**2)
        for group in e.optimizer.param_groups:
            group["lr"] = self.lr*factor
        e.optimizer.zero_grad(set_to_none=True)
        if e.budget:
            e.budget.lr = self.lr*factor
            e.budget.prepare()
            for group in e.budget.optimizer.param_groups:
                group["lr"] = self.lr*factor
        # Do not retain autocast graph tensors from a prefix already
        # backpropagated through. All short branches share a single backward.
        mixed = torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=True) if self.device.type=="cuda" else nullcontext()
        with mixed:
            cost = self._exercise(lesson,separate)
        if not torch.isfinite(cost):
            raise FloatingPointError("Nonfinite developmental loss")
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(e.optimized,1.,error_if_nonfinite=True)
        tracked = (self.core.memory_key.weight, self.core.reasoner.continue_head.weight,
                   self.core.reconsider.weight_hh, self.core.blocks[0].input.weight)
        signals = [p.grad.norm() if p.grad is not None else cost.new_zeros(()) for p in tracked]
        if e.budget:
            e.budget.commit()
        e.optimizer.step()
        e.steps += 1
        stats = torch.stack([cost.detach(),norm,*signals]).tolist()
        return dict(family=lesson.family, topic=lesson.topic, loss=stats[0]+self.partial,
                    norm=stats[1], gradients=dict(zip(("memory","exit","transition","first"),stats[2:])),
                    lr=self.lr*factor, depth=self.depth.tolist(), shift=self.shift,
                    separate=bool(separate and lesson.turns))
