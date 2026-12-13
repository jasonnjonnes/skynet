"""Sleep and delayed feedback on independently generated practice worlds."""
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from .development import Evidence, assess
from .subconscious import Synapses, forecast, effect
from .verifier_targets import targets
from .writer_replay import ReplayBatch


def examples(key, batch, bits, device, mode, *, checked=False):
    """Two independent views of each law, with relabeled sensors and new inputs.

    Legacy mixed batches include parity, switches and three-input majority.
    Continual practice additionally includes signed two-input conjunctions.
    Three-input parity is reserved for development. Family IDs are never inputs.
    """
    if bits < 7 or batch % 2 or mode not in ("mixed", "compound", "transfer", "stable"):
        raise ValueError("Need at least seven sensors and paired practice rows")
    rng = torch.Generator(device=device).manual_seed(key)
    half = batch//2
    def rand(*shape):
        return torch.rand(shape, generator=rng, device=device)
    states = rand(half, 1 << bits).argsort(1)[:, :120].reshape(half, 2, 60)
    signals = ((states[..., None] >> torch.arange(bits, device=device)) & 1).float()*2-1
    sensors = rand(half, bits, bits)-torch.eye(bits, device=device)
    inputs = sensors.topk(3).indices
    signs = torch.where(rand(half, bits, 3)<.5, -1., 1.)
    abc = signals.gather(-1, inputs.flatten(1)[:, None, None].expand(-1, 2, 60, -1))
    a,b,c = (abc.unflatten(-1, (bits,3))*signs[:, None, None]).unbind(-1)
    kind = rand(half, 1, 1, bits)
    flip = a*b*c if mode == "transfer" else torch.where(
        kind < .35, a, torch.where(kind < .7, a*b, (a+b+c).sign()))
    if mode == "compound":
        conjunction = torch.where((a>0) & (b>0), 1., -1.)
        flip = torch.where(kind<.25,a,torch.where(kind<.50,a*b,
                           torch.where(kind<.75,conjunction,(a+b+c).sign())))
    active = rand(half, bits).argsort(-1) < 3
    flips = torch.where(active[:,None,None], flip, -1.)
    perm = rand(half, 2, bits).argsort(-1)
    def change(x):
        return x.gather(-1, perm[:, :, None].expand_as(x)).flatten(0, 1)
    x, target = change(signals), change(flips)
    y = -x[:, :28]*target[:, :28]
    if mode in ("mixed","compound"):
        # A fraction of devices are pure distractors. Surprise by itself
        # cannot improve the forecast of a different random observation.
        corruption = rand(batch,1,1)
        y = torch.where((corruption<.25) & (rand(*y.shape)<.05), -y, y)
        noise = corruption < .08
        y = torch.where(noise, torch.where(rand(*y.shape)<.5,-1.,1.), y)
        # Pure distractors are random experiments. Only simulated sensor
        # corruption has a separate underlying clean answer.
        target[:,:28] = torch.where(noise, effect(x[:,:28],y), target[:,:28])
        target[:, 28:] = torch.where(noise, torch.where(rand(*target[:,28:].shape)<.5,-1.,1.),
                                     target[:,28:])
    data = (x[:,:28], y, x[:,28:], target[:,28:], perm.flatten(0,1))
    return (*data, target[:,:28]) if checked else data


@torch.no_grad()
def slow_predictions(net, state, q, values):
    return forecast(state.memory.slow, net.cues(q, values, torch.zeros_like(state.context)))


def logscore(logits, target):
    return F.logsigmoid(logits * target).mean((1,2))


def agreement(concepts, perm):
    """Agreement across independent views, with a variance term against collapse."""
    aligned = concepts.gather(1, perm.argsort(1)[...,None].expand_as(concepts))
    distance = (aligned[::2] - aligned[1::2]).square().mean()
    spread = aligned.flatten(0,1).std(0, unbiased=False)
    return distance + (.05-spread).relu().mean()


def practice(net, opt, table, key, batch, *, replay=None, delayed=None, inquiry=None, metrics=None,
             promotions=None, mode="mixed", collect=None, rehearsal=None, local_events=None):
    """Learn from actual observations. Use other practice inputs to score progress.

    The historical replay control gets the same decisions and support. A
    continual trial can instead supply its own exact-gain inquiry sampler.
    """
    values = table.detach().requires_grad_(local_events is None)
    x,y,q,t,perm,checked = examples(key, batch, net.bits, values.device, mode, checked=True)
    if promotions is not None:
        if net.skills is None:
            raise ValueError("Bind a library for continual promotion")
        # Reserve independent cases before scoring any updates or choices.
        q, review_q = q.chunk(2,1)
        t, review_t = t.chunk(2,1)
        verified = []
    state = net.empty(batch)
    rng = torch.Generator(device=x.device).manual_seed(key+193)
    rows = torch.arange(batch, device=x.device)
    taken = torch.zeros(batch, 16, dtype=torch.bool, device=x.device)
    choices, losses, actions = [], [], []
    prior_logits = net.predict(state,q,values)
    prior_draft = prior_logits
    previous = logscore(prior_logits,t)
    old_slow = slow_predictions(net,state,q,values)
    history = x[:,:0]
    verifier_losses, calibration, recall_losses, credit = [], [], [], []
    def hits(logits):
        return ((logits.detach()>0)==(t>0)).all(-1)
    records = []
    for i in range(7):
        if 1 <= i <= 4:
            logits, gains = net.options(state, x[:,4:20], values)
            # Collect experience for all four training moves. At evaluation a
            # learner can decline any further observations, including the first.
            if inquiry is not None:
                if replay is not None:
                    raise ValueError("Cannot combine fixed replay and active sampling")
                selected = inquiry(net, state, values, x[:,4:20], y[:,4:20],
                                   q, t, gains, taken, rng)
            elif replay is None:
                probs = logits[:, :-1].masked_fill(taken.clone(), -torch.inf).softmax(-1)
                selected = torch.multinomial(probs.detach(), 1, generator=rng).flatten()
            else:
                selected = replay[:, i-1]
            taken[rows, selected] = True
            choices.append(selected)
            a,b = x[rows, selected+4, None], y[rows, selected+4, None]
            grade = checked[rows, selected+4, None]
            # Save the prior for every choice, never retain its graph.
            record = (state.memory.detached(), net.cues(a, values, state.context)[:,0].detach(),
                      effect(a,b)[:,0])
        else:
            start = {0:0, 5:20, 6:24}[i]
            a,b = x[:,start:start+4], y[:,start:start+4]
            grade = checked[:,start:start+4]
        with torch.no_grad():
            guess = net.predict(state,a,values) > 0
            if local_events is not None:
                # Only the action actually taken and its observed (possibly
                # noisy) result. Neither the private clean grade nor any probes.
                local_events.append((a.detach(), b.detach(), torch.where(guess, -a, a).detach()))
        draft = []
        state, predicted = net.observe(state, a, b, values, before_recall=draft.append)
        if promotions is not None:
            verified.append(-a*grade)
        # Keep previous and current writer credit in the same unassisted
        # coordinates. A temporary recalled rule can change both endpoints.
        unassisted = draft[0] if draft else state
        written = net.predict(unassisted, q, values)
        with torch.no_grad():
            current_logits = net.predict(state, q, values) if draft else written.detach()
        direct = logscore(written,t)
        gain = (direct-logscore(prior_draft,t)).detach()
        current = logscore(current_logits,t)
        if net.skills is not None:
            recall_losses.append(net.recall_loss(state,written.detach(),current_logits.detach(),t.detach()))
        # Only sleep sees the clean support grades and disjoint practice keys.
        # Their labels never enter the active state, proposal, or its rate.
        new_slow = slow_predictions(net,unassisted,q,values)
        # Pre-observation predictions refer to live state. The post-observation
        # verifier evaluates the writer's own change, without library credit.
        old_ok,new_ok = hits(prior_draft),hits(written)
        pre, post = targets(prior_logits,current_logits,old_slow,new_slow,t,a,history,q)
        if draft:
            # Only the first post label concerns live predictions. The other
            # two already use slow-only weights, so no second probe search.
            post[:,0] = (new_ok.sum(1)>old_ok.sum(1)).float()
        report = state.monitor.last
        correct = guess.eq(grade>0).float()
        verifier_losses.append(report.sleep_loss(pre,post,checked=correct))
        calibration.append((report.prediction.confidence.detach()-correct).square().flatten())
        history = torch.cat((history,a),1)
        assisted_ok = hits(current_logits)
        credit.append(torch.stack([(new_ok.float()-old_ok.float()).mean(),
                                   (assisted_ok.float()-new_ok.float()).mean(),
                                   (assisted_ok.float()-hits(prior_logits).float()).mean()]))
        if 1 <= i <= 4:
            if inquiry is None:
                actions.append(net.drive.loss(gains, selected, previous, current))
            records.append((*record,gain))
            if collect is not None:
                with torch.no_grad():
                    probes = net.cues(q,values,unassisted.context)
                    # Reward successful combinations only when they beat
                    # their strongest single direction on unseen practice.
                    weights = unassisted.memory.fast
                    axis = weights.abs().argmax(-1,keepdim=True)
                    single = torch.zeros_like(weights).scatter_(-1,axis,weights.gather(-1,axis))
                    strongest = forecast(single,probes)
                    changes = (t>0).any(1) & (t<0).any(1)
                    def agreement_rate(logits):
                        return ((logits>0)==(t>0)).float().mean(1)
                    improvement = (agreement_rate(forecast(weights,probes))-
                                   agreement_rate(strongest)).clamp_min(0.)
                    grouped = (improvement*changes).sum(1)/changes.sum(1).clamp_min(1)
                    novelty = (history[:,:-1]!=a).float().mean(-1).amin(1)
                    collect.append(ReplayBatch.capture(record,probes,t,predicted,gain,
                        (old_ok & ~new_ok).float().mean(1),
                        confidence=report.prediction.confidence,correct=correct,
                        gained=(new_ok & ~old_ok).float().mean(1),
                        disagreement=(assisted_ok!=new_ok).float().mean(1),
                        novelty=novelty,grouped=grouped))
        improvement = (gain*6).tanh()
        losses.append(-direct.mean()+.1*F.mse_loss(predicted, improvement))
        prior_logits, prior_draft, old_slow = current_logits.detach(), written.detach(), new_slow
        previous = current
    # Consolidated memory is evaluated without the transient concept or context.
    slow = forecast(state.memory.slow, net.cues(q, values, torch.zeros_like(state.context)))
    loss = (torch.stack(losses).mean() - .35*logscore(slow,t).mean()
            + .10*agreement(state.concepts,perm))
    if actions:
        loss = loss + .1*torch.stack(actions).mean()
    recall_loss = torch.stack(recall_losses).mean() if recall_losses else loss.new_zeros(())
    replay_loss = rehearsal.loss(net.writer) if rehearsal is not None else loss.new_zeros(())
    loss = loss + .1*recall_loss + .15*replay_loss
    if delayed is not None:
        old, delayed_credit = delayed
        memories, inputs, effects, gains = zip(*old,strict=True)
        memory = Synapses(*(torch.cat(parts) for parts in zip(*(m.tensors() for m in memories))))
        _, decision = net.writer(memory, torch.cat(inputs), torch.cat(effects))
        # Individual practice progress plus a shared delayed generation score.
        # This is an auxiliary target, not causal attribution to any one edit.
        target = (6*torch.cat(gains)[:,None]+10*delayed_credit).tanh().expand_as(decision.expected_gain)
        loss = loss + .15*F.mse_loss(decision.expected_gain, target)
    verifier_loss = torch.stack(verifier_losses).mean()
    opt.zero_grad(set_to_none=True)
    (loss + verifier_loss).backward()
    # Keep advisory and recall losses out of the writer's clipping budget.
    torch.nn.utils.clip_grad_norm_([p for k,p in net.named_parameters()
                                   if not k.startswith(("verifier.","circuits.recall."))],
                                  2., error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(net.circuits.recall.parameters(), 1., error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(net.verifier.parameters(), 1., error_if_nonfinite=True)
    if local_events is None and not torch.isfinite(values.grad).all():
        raise FloatingPointError("Nonfinite practice signal")
    if promotions is not None:
        # Corrected support can grade a candidate during sleep. It never
        # enters the live observation stream or generates a candidate.
        history = replace(state.experience,y=torch.cat(verified,1))
        counts = net.promote(replace(state,experience=history),table,review_q,-review_q*review_t)
        if state.retrieval is not None:
            counts.update(recalled_memories=int(state.retrieval.memories.sum()),
                          recalled_rows=int(state.retrieval.skills.sum()))
        promotions.update(counts)
    opt.step()
    net.verifier.trained_steps.add_(1)
    if metrics is not None:
        changes = torch.stack(credit)
        metrics.append(dict(loss=float(verifier_loss.detach()), brier=float(torch.cat(calibration).mean()),
                            writer_gain=float(changes[:,0].mean()),recall_gain=float(changes[:,1].mean()),
                            inquiry_gain=float(changes[1:5,2].mean()),recall_loss=float(recall_loss.detach()),
                            replay_loss=float(replay_loss.detach()),
                            steps=int(net.verifier.trained_steps)))
    gradient = values.grad.detach() if local_events is None else None
    return gradient, records, torch.stack(choices,1), float(loss.detach())


@dataclass
class Checks:
    efficiency: float
    transfer: float
    retained: torch.Tensor
    revisions: float
    slow: torch.Tensor
    unassisted: torch.Tensor | None = None
    injected: torch.Tensor | None = None
    unassisted_efficiency: float | None = None
    unassisted_transfer: float | None = None
    unassisted_revisions: float | None = None
    key: int | None = None
    retention: tuple | None = None

    def without_library(self):
        if self.unassisted is None:
            return self
        return Checks(self.unassisted_efficiency,self.unassisted_transfer,
                      self.unassisted,self.unassisted_revisions,self.slow)


@torch.no_grad()
def development_checks(net, table, batch, old=None, *, key=875001, retention=None):
    """Repeat old development tasks from scratch, with and without recall.

    Optional retention=(inputs, observations, probes, signed effects) supplies
    previously studied practice tasks. Never pass exam data to a review.
    """
    if old is not None:
        if old.key is not None and old.key != key:
            raise ValueError("Repeat the original development tasks for review")
        if retention is not None:
            raise ValueError("The initial review owns the fixed retention tasks")
        retention = old.retention
    samples = [examples(key+i, batch, net.bits, table.device, mode)
               for i, mode in enumerate(("stable","transfer"))]
    x,y,q,t = (torch.cat([case[i] for case in samples]) for i in range(4))
    if retention is not None:
        if old is None:
            retention = tuple(v.detach().to(table).clone() for v in retention)
        a,b,questions,truth = retention
        if (a.ndim!=3 or a.shape!=b.shape or a.size(1)<8 or questions.shape!=truth.shape
                or questions.shape[::2]!=a.shape[::2] or a.size(2)!=net.bits
                or not all((v.abs()==1).all() for v in retention)
                or (a[:,:8,None]==questions[:,None]).all(-1).any()):
            raise ValueError("Use eight observations and disjoint signed retention probes")
    else:
        questions,truth = q[:batch],t[:batch]

    def run():
        state = net.empty(len(x))
        accuracies = []
        for offset in range(0,16,4):
            state,_ = net.observe(state,x[:,offset:offset+4],y[:,offset:offset+4],table)
            correct = ((net.predict(state,q,table)>0)==(t>0)).all(-1)
            accuracies.append(correct.float().mean(1))
            if offset==4:
                retained = correct[:batch]
                slow = state.memory.slow[:batch]
        if retention is not None:
            prior = net.empty(len(a))
            for offset in (0,4):
                prior,_ = net.observe(prior,a[:,offset:offset+4],b[:,offset:offset+4],table)
            retained = ((net.predict(prior,questions,table)>0)==(truth>0)).all(-1)
            slow = prior.memory.slow
        accuracy = torch.stack(accuracies).mean(0)
        return Checks(float(accuracy[:batch].mean()),float(accuracy[batch:].mean()),retained,
                      float(state.depth.mean()/state.events),slow)

    live = run()
    library = net.skills
    bare = live
    if library is not None and len(library.library):
        # Rerun the entire trajectory. Stripping the last retrieval alone
        # leaves earlier recalled answers in the recurrent feedback pathway.
        try:
            net.skills = type(library)(library.space,minimum=library.minimum,compose=library.compose)
            bare = run()
        finally:
            net.skills = library
    slow = live.slow.clone() if old is None else old.slow
    cues = net.cues(questions,table,table.new_zeros(len(questions),8))
    injected = ((forecast(slow,cues)>0)==(truth>0)).all(-1)
    return replace(live,slow=slow,unassisted=bare.retained,injected=injected,
                   unassisted_efficiency=bare.efficiency,unassisted_transfer=bare.transfer,
                   unassisted_revisions=bare.revisions,key=key,retention=retention)


class Review:
    """Three-cycle evidence, with a queue of the originating writer decisions."""
    def __init__(self, initial):
        self.initial = initial
        self.unresolved = torch.zeros_like(initial.retained)
        self.history = []
        self.writer_history = []
        self.writer_unresolved = torch.zeros_like(initial.retained)
        self.records = []
        self.pending = None

    @staticmethod
    def _change(base,current,unresolved):
        if base.retained.shape != current.retained.shape:
            raise ValueError("Inconsistent retention panel")
        new_loss = base.retained & ~current.retained
        caught_up = unresolved & current.retained
        # Credit each recovery once. Persistent damage remains in retention.
        recovery = caught_up.float().mean() - (new_loss & ~unresolved).float().mean()
        change = Evidence(current.efficiency-base.efficiency, current.transfer-base.transfer,
                          float(current.retained.float().mean()-base.retained.float().mean()),
                          float(recovery), (base.revisions-current.revisions)/3.)
        return change,new_loss

    def update(self, current, record):
        change,self.unresolved = self._change(self.initial,current,self.unresolved)
        writer,self.writer_unresolved = self._change(self.initial.without_library(),
                                                     current.without_library(),self.writer_unresolved)
        self.history.append(change)
        self.writer_history.append(writer)
        self.records.append(record)
        verdict = assess(self.history)
        if verdict.status != "pending":
            self.pending = (self.records.pop(0), assess(self.writer_history).credit)
        return change, verdict
