"""Persistent slow weights for complete tasks and rebindable output skills."""
from collections import Counter
from dataclasses import dataclass, replace, fields

import torch
from torch.nn import functional as F

from .plastic_hierarchy import Outcome, decide
from .skill_library import SkillLibrary
from .skill_index import BehaviorIndex
from .subconscious import effect


@dataclass(frozen=True)
class Experience:
    """Only observed support. Never serialized or copied into a new task."""
    x: torch.Tensor
    y: torch.Tensor
    def fork(self, rows):
        return Experience(self.x[rows], self.y[rows])


@dataclass(frozen=True)
class Retrieval:
    memories: torch.Tensor
    skills: torch.Tensor
    weights: torch.Tensor | None = None
    strength: torch.Tensor | None = None
    hypotheses: torch.Tensor | None = None
    votes: torch.Tensor | None = None

    def fork(self, rows):
        return Retrieval(*(None if getattr(self,f.name) is None else getattr(self,f.name)[rows]
                           for f in fields(self)))

    def disagreement(self, cues, local):
        """Expected response disagreement for unobserved possible readings."""
        signs = (torch.einsum("bokf,btf->botk",self.hypotheses,cues)>0).float()
        chance = (signs*self.votes[:,:,None,:]).sum(-1)
        own = (local@cues.mT>0).float()
        # Keep the possibility that none of the retrieved candidates apply.
        mix = .75*chance + .25*own
        supported = self.votes.sum(-1)>0
        return ((4*mix*(1-mix))*supported[...,None]).sum(1)/supported.sum(1,keepdim=True).clamp_min(1)


def distinct(rows):
    return len(torch.unique(rows,dim=0)) == len(rows)


def _checks(group, before, after, confidence):
    return [Outcome(f"{group}-{i}",group,bool(a),bool(b),float(p))
            for i,(a,b,p) in enumerate(zip(before,after,confidence,strict=True))]


def _verdict(kind, lessons, primary, retained):
    checks = [*primary,*retained]
    verdict = decide(kind,{f"recall-{i}" for i in range(lessons)},checks)
    return verdict


class WorldSkills:
    """A library bound to one learner and sensory encoding.

    Memories preserve output positions. Skills store just one response row
    in a canonical slot, allowing a new output to use the learned function.
    Neither retrieval path receives the episode identity or a rule label.
    """
    def __init__(self, space, *, library=None, minimum=4, memory=True, skills=True, compose=True,
                 consensus=True):
        self.library = SkillLibrary(space) if library is None else library
        if not self.library.matches(space) or type(minimum) is not int or minimum < 2:
            raise ValueError("Incompatible library or invalid minimum evidence")
        self.space = space
        self.minimum = minimum
        self.memory, self.skills, self.compose = memory, skills, compose
        self.consensus = consensus
        self.index = BehaviorIndex()

    def rebind(self,space):
        return WorldSkills(space,library=self.library.continued(space),minimum=self.minimum,
                           memory=self.memory,skills=self.skills,compose=self.compose,
                           consensus=self.consensus)

    def save(self,path):
        self.library.save(path)

    @classmethod
    def load(cls, path, space, **options):
        return cls(space,library=SkillLibrary.load(path,space),**options)

    @torch.no_grad()
    def promote(self, net, state, table, q, observed):
        """Review a checked session after sleep, before exposing any exam.

        The first half of fresh probes tests transfer from empty memory.
        The second checks retention against the live pre-reset learner.
        Grade individual responses independently of whole-task success.
        """
        trace = state.experience
        if trace is None:
            raise ValueError("Enable the library before collecting experience")
        x,y = trace.x,trace.y
        if (q.ndim!=3 or observed.shape!=q.shape or q.shape[::2]!=x.shape[::2]
                or q.size(1)<6 or not ((q.abs()==1)&(observed.abs()==1)).all()
                or x.size(1)<1):
            raise ValueError("Expected aligned independent signed practice probes")
        joined = torch.cat((x,q),1).cpu()
        if not all(distinct(group) for group in joined):
            raise ValueError("Repeated support or overlapping promotion probes")
        # Preview the exact slow matrix in a fresh task. No transient context,
        # prior answers, optimizer history or current relation bank is restored.
        weights = state.memory.slow.detach().clone()
        if not torch.isfinite(weights).all():
            raise FloatingPointError("Invalid consolidated weights")
        blank = net.empty(len(x))
        preview = replace(blank,memory=replace(blank.memory,fast=weights,slow=weights))
        inputs = torch.cat((x,q),1)
        target = effect(inputs,torch.cat((y,observed),1))>0
        # Score what the candidate preserves independently. The native
        # forecast cannot earn promotion credit on a skill's behalf.
        fresh, forecast = net.predict_with_confidence(preview,inputs,table,core=False)
        correct = ((fresh>0)==target).cpu()
        confidence = forecast.confidence.cpu()
        empty = ((net.predict(blank,inputs,table,core=False)>0)==target).cpu()
        current = ((net.predict(state,q,table,core=False)>0)==target[:,x.size(1):]).cpu()
        n,half = x.size(1),q.size(1)//2
        replay = slice(0,n)
        transfer = slice(n,n+half)
        retention = slice(n+half,None)
        totals = Counter()
        memories,portable_rows = [],[]
        weights = weights.cpu()
        support = target[:,:n].cpu()
        for row,w in enumerate(weights):
            totals["episodes"] += 1
            # Memory recall is graded on the entire state.
            seen = _checks("recall",empty[row,replay].all(-1),correct[row,replay].all(-1),
                           confidence[row,replay].amin(-1))
            prior = _checks("retention",current[row,half:].all(-1),correct[row,retention].all(-1),
                            confidence[row,retention].amin(-1))
            verdict = _verdict("memory",n,seen,prior)
            complete = verdict.approved and bool(w.count_nonzero())
            if not complete:
                totals["memory_held"] += 1
            else:
                memories.append(w)
                totals["memory"] += 1
            # Responses without evidence of variation are poor portable skills.
            active = support[row].any(0) & ~support[row].all(0)
            for j in active.nonzero().flatten().tolist():
                new = _checks("transfer",empty[row,transfer,j],correct[row,transfer,j],
                              confidence[row,transfer,j])
                old = _checks("retention",current[row,half:,j],correct[row,retention,j],
                              confidence[row,retention,j])
                if not _verdict("skill",n,new,old).approved or not w[j].count_nonzero():
                    totals["skill_held"] += 1
                    continue
                portable = torch.zeros_like(w)
                portable[0] = w[j]
                portable_rows.append(portable)
                if not complete:
                    totals["partial"] += 1
                # A compound must demonstrate gains beyond its strongest
                # individual direction on disjoint, never-written probes.
                if (w[j].abs()>.12*w[j].abs().max()).sum()>1:
                    axis = w[j].abs().argmax()
                    single = (net.cues(q[row:row+1,:half],table,blank.context[row:row+1])
                              [0,:,axis]*w[j,axis].item())>0
                    wins = (single==target[row,transfer,j]).sum().item()
                    if int(correct[row,transfer,j].sum())>wins:
                        totals["compound_gain"] += 1
                totals["skill"] += 1
        # Evaluate natural addressing on study evidence only. Probes never
        # participate in retrieval. Count the marginal benefit versus the
        # previously active bank with the very same local writer state.
        draft = replace(state,retrieval=None)
        before = self.auto_recall(net,draft,table)
        self.index.add(self.library,"memory",memories,table,totals)
        self.index.add(self.library,"skill",portable_rows,table,totals)
        after = self.auto_recall(net,draft,table)
        def passed(s):
            return ((net.predict(s,q,table)>0)==target[:,n:]).all(-1)
        a,b = passed(before),passed(after)
        totals.update(natural_gains=int((b&~a).sum()),natural_losses=int((a&~b).sum()))
        return dict(totals)

    def eligible(self, trace):
        codes = ((trace.x>0).long() << torch.arange(trace.x.size(-1),device=trace.x.device)).sum(-1)
        ordered = codes.sort(1).values
        return (ordered[:,1:]!=ordered[:,:-1]).sum(1)+1 >= self.minimum

    def auto_recall(self, net, state, table):
        """Re-evaluate temporary predictions after every new observation."""
        if state.experience.x.size(1)<self.minimum:
            return state
        result,_ = self.retrieve(net,state,table,dynamic=True,memory=self.memory,skills=self.skills)
        return result

    def _provisional(self,net,state,table,memory,skills):
        trace = state.experience
        local = state.memory.fast
        batch,outputs,width = local.shape
        selected = torch.zeros(batch,outputs,device=local.device,dtype=torch.bool)
        complete = selected[:,0].clone()
        if not len(self.library) or trace is None or trace.x.size(1)<self.minimum:
            hit = Retrieval(complete,selected)
            return replace(state,retrieval=hit),hit
        with torch.no_grad():
            # A finite window permits recovery after the world changes.
            window = max(16,self.minimum)
            recent = Experience(trace.x[:,-window:],trace.y[:,-window:])
            eligible = self.eligible(recent)
            cues = net.cues(recent.x,table,torch.zeros_like(state.context))
            target = effect(recent.x,recent.y)
            n = target.size(1)
            full = self.index.candidates(self.library,"memory",table) if memory else None
            rows = self.index.candidates(self.library,"skill",table) if skills else None
            proposal = torch.zeros_like(local)
            alternatives = probabilities = None
            if full is not None:
                if full.shape[1:]!=local.shape[1:]:
                    raise ValueError("Wrong skill weight layout")
                masks = []
                for group in full.split(32):
                    result = torch.einsum("btf,kof->bkto",cues,group)
                    masks.append(((result>0)==(target[:,None]>0)).all((2,3)))
                matches = torch.cat(masks,1)
                count = matches.sum(1)
                complete = (count==1)&eligible
                proposal = full[matches.long().argmax(1)]
                if self.consensus:
                    # Restudying the same task can produce nearby revisions
                    # that remain distinct under a different sensory gate.
                    # Retain all versions. Borrow their mean only when every
                    # output agrees in direction across *all* matches.
                    valid,indices = matches.float().topk(min(6,len(full)),dim=1)
                    pool = full[indices]
                    share = valid/valid.sum(1,keepdim=True).clamp_min(1)
                    average = (pool*share[:,:,None,None]).sum(1)
                    aligned = F.cosine_similarity(pool,average[:,None],dim=-1)>.95
                    both_blank = (pool==0).all(-1)&(average[:,None]==0).all(-1)
                    agree = (aligned|both_blank|~valid.bool()[:,:,None]).all((1,2))
                    multiple = (count>1)&eligible
                    use = multiple&(count<=6)&agree
                    complete = complete|use
                    proposal = torch.where(use[:,None,None],average,proposal)
                    alternatives = pool.transpose(1,2)
                    probabilities = (share*multiple[:,None])[:,None].expand(-1,outputs,-1)
            candidates = votes = None
            agreement = strength = local.new_zeros(batch,outputs)
            ambiguity = torch.zeros_like(strength)
            if rows is not None:
                effect_sign = ((cues@rows.T)>0).float()*2-1
                errors = ((n-target.mT@effect_sign)/2).round()
                # Keep competing and close explanations available for inquiry.
                # Exact candidates dominate expression, but new evidence can
                # shift this distribution away from yesterday's winner.
                cost,idx = errors.topk(min(len(rows),6),dim=-1,largest=False)
                candidates = rows[idx]
                votes = (-3.*cost).softmax(-1)
                changes = (target>0).sum(1)
                varied = (changes>0)&(changes<n)
                plausible = varied & eligible[:,None] & (cost[...,0]<=1)
                votes = votes*plausible[...,None]
                mean = (votes[...,None]*candidates).sum(2)
                agreement = (votes[...,None]*F.normalize(candidates,dim=-1)).sum(2).norm(dim=-1)
                competitors = ((target.mT@cues.sign()).abs()==n).sum(-1)
                ambiguity = (competitors.float()-1).clamp_min(0)
                # Unresolved hypotheses can trigger questions without taking
                # over the response. A recent contradiction revokes a match.
                supported = (changes>=2)&(changes<=n-2)&(cost[...,0]==0)
                selected = (supported & plausible & (agreement>.80)
                            & (competitors<=1) & ~complete[:,None])
                proposal = torch.where(complete[:,None,None],proposal,mean)
            if alternatives is not None:
                if candidates is None:
                    candidates,votes = alternatives,probabilities
                else:
                    # Use the competing whole tasks to choose a discriminating
                    # observation, even when they disagree too much to borrow.
                    votes = torch.cat((votes*(~multiple[:,None,None]),probabilities),-1)
                    candidates = torch.cat((candidates,alternatives),2)
            applied = complete[:,None]|selected
            similarity = F.cosine_similarity(local,proposal,dim=-1)
            coverage = target.mean(1).abs()
            current = ((local@cues.mT).sign()==target.mT).float().mean(-1)
            prior = torch.where(complete[:,None],3.+.15*(n-4),
                                -.4+.38*(n-4)+agreement-.5*coverage)
            features = torch.stack((current,coverage,similarity,agreement,ambiguity,
                        state.memory.protection.mean(-1),complete[:,None].expand_as(current).float(),
                        state.context[:,4:5].expand_as(current),torch.full_like(current,n/16)),dim=-1)
        strength = net.circuits.trust(features,prior)*applied.float()
        hit = Retrieval(complete,selected,proposal,strength,candidates,votes)
        return replace(state,retrieval=hit),hit

    def retrieve(self, net, state, table, *, memory=True, skills=True, skip=None, dynamic=False):
        """Live recall is provisional. Preserve fixed reads for historical audits."""
        if dynamic:
            return self._provisional(net,state,table,memory,skills)
        trace = state.experience
        chosen = torch.zeros_like(state.memory.fast)
        used = torch.zeros(chosen.shape[:2],device=chosen.device,dtype=torch.bool)
        episodes = used[:,0].clone()
        def finish():
            if not used.any():
                return state, Retrieval(episodes,used)
            mask = used[:,:,None]
            mem = replace(state.memory, fast=torch.where(mask,chosen,state.memory.fast),
                          slow=torch.where(mask,chosen,state.memory.slow))
            # The new task's concept correction belongs to its original draft.
            # Recompute it on the next real observation.
            relation = state.relation.masked_fill(mask,0.)
            return replace(state,memory=mem,relation=relation), Retrieval(episodes,used & ~episodes[:,None])
        if trace is None or trace.x.size(1) < self.minimum or not len(self.library):
            return finish()
        # Search is discrete. Keep gradients on untouched rows of the live
        # memory and relations when another row is replaced in finish().
        with torch.no_grad():
            visible = net.cues(trace.x,table,torch.zeros_like(state.context))
        eligible = self.eligible(trace)
        if skip is not None:
            eligible &= ~skip
        target = effect(trace.x,trace.y)>0
        def bank(kind):
            rows = self.library.entries(kind)
            if not rows:
                return None
            values = torch.cat([item.weights for item in rows]).to(visible)
            if values.shape != (len(rows),*chosen.shape[1:]):
                raise ValueError("Wrong skill weight layout")
            return values
        full = bank("memory") if memory else None
        if full is not None:
            # Score every stored matrix against the observations. A matching
            # pattern must include all outputs, including unchanged devices.
            match = []
            for chunk in full.split(64):
                scores = torch.einsum("btf,kof->bkto",visible,chunk)
                match.append(((scores>0)==target[:,None]).all((2,3)))
            matches = torch.cat(match,1)
            episodes = (matches.sum(1)==1) & eligible
            chosen[episodes] = full[matches[episodes].long().argmax(1)]
            used[episodes] = True
        portable = bank("skill") if skills else None
        if portable is not None:
            rows = portable[:,0]
            evidence = (visible @ rows.T)>0
            # Bitwise agreement with the support is a key into stored weights.
            # Require every observed sign and reject ambiguous directions.
            matches = (evidence[:,:,:,None]==target[:,:,None,:]).all(1).transpose(1,2)
            # A novel relationship can match a familiar row by accident.
            # Count competing directions in the *visible* sensory basis,
            # including alternatives which were never in the library.
            # Composite responses can still qualify with no single-cue fit.
            signs = target.float()*2-1
            align = (signs.mT @ visible.sign()).abs()
            competitors = (align==visible.size(1)).sum(-1)
            positives = target.sum(1)
            varied = (positives>=2) & (positives<=target.size(1)-2)
            supported = varied & (competitors<=1) & ~used & eligible[:,None]
            candidates = matches.float() @ F.normalize(rows,dim=1)
            count = matches.sum(-1)
            consistent = candidates.norm(dim=-1) >= .96*count
            apply = supported & (count>0) & consistent
            average = (matches.float() @ rows)/count.clamp_min(1).unsqueeze(-1)
            chosen[apply] = average[apply]
            used |= apply
        return finish()
