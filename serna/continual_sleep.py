"""Connect the value of a reading to the next generation's experience."""
from collections import Counter, deque
from copy import deepcopy
from hashlib import sha256

import torch

from .metaplastic import MetaWriter
from .world_development import practice
from .world_value import objective
from .world_value_train import alternatives
from .writer_replay import ReplayBatch


def consolidate_experience(net, table, x, observed, checks, outcomes, *, guided=True):
    """One completed subject lesson and its sleep replay.

    Keep explicit commitment separate from speculative calls to observe().
    Independent random worlds have incompatible response functions. They
    still train the writer in generation() without becoming a global prior.
    """
    if net.skills is None:
        raise ValueError("Bind an empty or existing practice library")
    policy = net.enable_core_learning()
    return policy.practice(net,table,x,observed,checks,outcomes,guided=guided)


class InquirySleep:
    """Fit a challenger in both arms. Only the loop deploys it after sleep."""
    def __init__(self, net, *, deploy, options=6):
        if not 2 <= options <= 13:
            raise ValueError("Need two to thirteen unused choices")
        self.deploy = deploy
        self.options = options
        self.active = net.inquiry_value
        self.active.eval().requires_grad_(False)
        self.shadow = deepcopy(self.active).train().requires_grad_(True)
        self.opt = torch.optim.AdamW(self.shadow.parameters(),lr=.0005,weight_decay=.001)
        self.pending = []
        self.history = deque(maxlen=3)
        self.replay = deque(maxlen=3)

    @torch.no_grad()
    def __call__(self, net, state, table, x, y, q, targets, gains, taken, rng):
        """Commit the real choice before collecting private practice labels."""
        if net.inquiry_value is not self.active or not gains.isfinite().all():
            raise ValueError("Missing or invalid active policy")
        selected = gains.masked_fill(taken,-torch.inf).argmax(1)
        rows = torch.arange(len(x),device=x.device)
        # Include the chosen move alongside random still-available alternatives.
        order = torch.rand(taken.shape,generator=rng,device=x.device).masked_fill(taken,-1)
        order[rows,selected] = 2.
        ids = order.topk(self.options,dim=1).indices
        inputs, actual = alternatives(net,table,state,x[rows[:,None],ids],y[rows[:,None],ids],
                                      q,targets)
        if not (inputs.isfinite().all() and actual.isfinite().all()):
            raise FloatingPointError("Invalid inquiry outcomes")
        self.pending.append((inputs,actual))
        return selected

    def update(self, key):
        if not self.pending:
            raise ValueError("No recorded decisions")
        fresh = tuple(torch.cat(items) for items in zip(*self.pending,strict=True))
        self.history.append(fresh)
        self.pending.clear()
        x,gains = (torch.cat(items) for items in zip(*self.history,strict=True))
        rng = torch.Generator(device=x.device).manual_seed(key)
        # Equal update counts for every generation, including small first buffers.
        for _ in range(6):
            ids = torch.randperm(len(x),generator=rng,device=x.device)[:96]
            loss = objective(self.shadow(x[ids]),gains[ids],True)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.shadow.parameters(),2.,error_if_nonfinite=True)
            self.opt.step()
        with torch.no_grad():
            x0,g0 = fresh
            before = self.active(x0)
            candidate = self.shadow(x0)
            if not candidate.isfinite().all():
                raise FloatingPointError("Nonfinite inquiry estimates")
            if self.deploy:
                self.active.load_state_dict(self.shadow.state_dict())
            return dict(deployed=self.deploy,decisions=len(x0),alternatives=g0.size(1),
                        selected_gain=float(g0[:,0].mean()),mean_gain=float(g0.mean()),
                        rms_prediction_change=float((before-candidate).square().mean().sqrt()))


def prepare(net, policy, *, deploy):
    # Only the task-side networks receive practice gradients. The old
    # log-probability drive is dormant, the active accuracy head is frozen.
    net.train().requires_grad_(True)
    net.drive.eval().requires_grad_(False)
    net.inquiry_value = policy
    inquiry = InquirySleep(net,deploy=deploy)
    opt = torch.optim.AdamW([
        dict(params=net.writer.parameters(),lr=.0007),
        dict(params=net.verifier.parameters(),lr=.0003),
        dict(params=[p for k,p in net.named_parameters()
                     if p.requires_grad and not k.startswith(("writer.","verifier."))],lr=.002)
    ],weight_decay=.001)
    return inquiry,opt


def _practice_transfer(writer, opt, first):
    """Train through a later lesson, separate from review and exam data."""
    from .meta_study import practice_loss

    # Independent of the curriculum's task keys, stable across resumes.
    key = int.from_bytes(sha256(f"later-lessons:{first}".encode()).digest()[:4], "big")
    worlds = 6
    # This optimizer also owns verifier and communication parameters. Clear
    # their prior gradients so AdamW skips them entirely on this extra step.
    opt.zero_grad(set_to_none=True)
    loss = practice_loss(writer, key, worlds=worlds)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite later-lesson practice loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(writer.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return dict(seed=key, worlds=worlds, loss=float(loss.detach()), grad_norm=float(norm))


def generation(net, opt, inquiry, review, current, *, seed, cycle, updates, batch,
               replay_mode="selective", generation_seed=None):
    if replay_mode not in ("selective","uniform","none") or updates<1 or batch<2 or batch%2:
        raise ValueError("Expected a replay mode, positive updates and paired practice")
    first = 72000000+seed*10000+cycle*updates
    if generation_seed is not None:
        identity = f"writer-practice:{seed}:{cycle}:{generation_seed}".encode()
        first = int.from_bytes(sha256(identity).digest()[:7],"big")
    from .hybrid_core import direct_writer
    local_events = [] if direct_writer(net.writer) else None
    total = torch.zeros_like(current.cues) if local_events is None else None
    if net.skills is None:
        net.bind_library(current.cues)
    promotions = Counter()
    records, actions, losses, metrics = [], [], [], []
    frozen = []
    replay = None
    if inquiry.replay and replay_mode!="none":
        replay = ReplayBatch.join(inquiry.replay).select(min(32,batch),first+495,replay_mode)
    for i in range(updates):
        key = first+i
        grad, visits, choices, loss = practice(net,opt,current.cues,key,batch,inquiry=inquiry,
                                              delayed=review.pending if i==0 else None,metrics=metrics,
                                              promotions=promotions,mode="compound",collect=frozen,
                                              rehearsal=replay if i==0 else None,
                                              local_events=local_events)
        records.extend(visits)
        actions.append(choices)
        losses.append(loss)
        if total is not None:
            total.add_(grad)
    diagnostics = inquiry.update(87000000+cycle+seed*1000)
    replay_stats = dict(mode=replay_mode,practice_seed=first,
                        available=sum(len(r.priority) for r in inquiry.replay),
                        selected=0 if replay is None else len(replay.priority),
                        priority=None if replay is None else float(replay.priority.mean()),
                        loss=metrics[0]["replay_loss"])
    inquiry.replay.append(ReplayBatch.join(frozen))
    credit = {k:sum(row[k] for row in metrics)/updates
              for k in ("writer_gain","recall_gain","inquiry_gain","recall_loss")}
    if local_events is None:
        patch = net.encoder.propose(net.writer,current,total,paths=8)
        if not patch.size or len(patch.layers)!=len(net.encoder.system.model.blocks):
            raise RuntimeError("Missing regional writes")
        origin = dict(method="feature_gradient")
    else:
        from .hybrid_regional import regional_proposal
        patch, origin = regional_proposal(net, current, local_events, paths=8)
    stats = dict(losses=losses,policy=diagnostics,verifier=metrics,
        replay=replay_stats,credit=credit, regional=origin,
        library=dict(promotions,slots=len(net.skills.library)),
        credit_used=review.pending[1] if review.pending is not None else None)
    if isinstance(net.writer, MetaWriter):
        stats["meta_practice"] = _practice_transfer(net.writer, opt, first)
    if net.transfer is not None and net.transfer.enabled:
        from .transfer_sleep import review as transfer_review
        stats["transfer_practice"] = transfer_review(net,current.cues,opt,first+56171)
    return patch, records, torch.cat(actions), stats
