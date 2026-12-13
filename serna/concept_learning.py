"""Online and sleep consolidation into the native regional forecast.

Use a fixed, label-free projection of the existing REFLECT prediction to
encode signed effects. The direct writer produces projection changes from
local activity. Archived controls retain their local regression update.
"""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save

from .hybrid_core import direct_writer, forecast_delta
from .subconscious import effect, forecast
from .world_skills import distinct


@dataclass(frozen=True)
class PredictionEdit:
    """Exact projection rows before and after one block of experiences."""
    before: torch.Tensor
    after: torch.Tensor

    def __post_init__(self):
        if (self.before.ndim!=2 or min(self.before.shape)<1 or self.before.shape!=self.after.shape
                or self.before.dtype!=self.after.dtype or not self.before.is_floating_point()
                or any(t.device.type!="cpu" or not t.isfinite().all() for t in (self.before,self.after))):
            raise ValueError("Invalid native projection edit")

    @property
    def size(self):
        return int((self.before!=self.after).sum())

    @torch.no_grad()
    def _change(self, model, reverse=False):
        self.__post_init__()
        w = model.predictor[-1].weight[:len(self.before)]
        expected, replacement = (self.after,self.before) if reverse else (self.before,self.after)
        if w.dtype!=expected.dtype or not torch.equal(w.detach().cpu(),expected):
            raise ValueError("Mismatched parent projection")
        w.copy_(replacement)

    def apply(self, model):
        self._change(model)

    def undo(self, model):
        self._change(model,True)

    @contextmanager
    def preview(self, model):
        self.apply(model)
        try:
            yield
        finally:
            self.undo(model)

    def save(self,path):
        self.__post_init__()
        with Path(path).open("xb") as stream:
            stream.write(save(dict(before=self.before.clone(),after=self.after.clone())))

    @classmethod
    def load(cls,path):
        tensors = load_file(path)
        if set(tensors)!={"before","after"}:
            raise ValueError("Incomplete native projection edit")
        return cls(**tensors)


class ConceptLearning:
    """Explicit writes at experience boundaries. observe() remains read-only
    with respect to the core, including on counterfactual inquiry branches.
    """
    def __init__(self, net):
        self.encoder = net.encoder
        self.bits = net.bits
        self.head = self.encoder.system.model.predictor[-1]
        if self.head.out_features<self.bits or self.encoder.reflection is None:
            raise ValueError("Missing native forecast or insufficient latent dimensions")
        self.device = self.head.weight.device
        self.enabled = True
        self.scale_by_margin = True
        self.source = self.weights()
        self.parent = net.skills.space if net.skills is not None else None
        # Choose low-energy directions once using the original model on the
        # input alphabet, before observing a single transition. No task key.
        # The same frozen decoder is used by every control and checkpoint.
        with torch.no_grad():
            raw = F.linear(self.encoder.reflection,self.head.weight.float(),self.head.bias.float())
            raw = raw.cpu().double()
            _,vectors = torch.linalg.eigh(raw.T@raw)
            self.axes = vectors[:,:self.bits].float().to(self.device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(114728)
            self.policy = nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,1)).to(self.device)
        self.opt = torch.optim.SGD(self.policy.parameters(),lr=.15)
        self.replay = deque(maxlen=3)
        self.stability = torch.zeros(self.bits,self.head.in_features,device=self.device)

    def weights(self):
        return self.head.weight.detach().cpu().clone()

    def features(self,x):
        ids = ((x>0).long()<<torch.arange(self.bits,device=x.device)).sum(-1)
        return self.encoder.reflection[ids]

    def raw(self,x):
        return F.linear(self.features(x),self.axes.T@self.head.weight.float(),
                        self.axes.T@self.head.bias.float())

    def blend(self, state, x, local):
        if not self.enabled:
            return local
        history = state.experience
        prior = (self.raw(x)*24).clamp(-4.,4.)
        if history is None or not history.x.size(1):
            return prior
        # Reduce only the contradicted outputs. A new mapping for one
        # action should leave the other learned relations available.
        a,b = history.x[:,-16:],history.y[:,-16:]
        mistakes = ((self.raw(a)>0)!=(effect(a,b)>0)).float().sum(1,keepdim=True)
        weight = .90*torch.exp(-2.*mistakes)
        if self.scale_by_margin:
            weight = weight*(prior.abs()/2.).clamp_max(1.)
        return torch.lerp(local,prior,weight)

    @torch.no_grad()
    def lesson(self,net,table,x,y,q,truth,*,guided=True):
        """Only committed experience can teach. Split checks before practice.

        Recombine whole experiences by assessing the previous stream's
        solution on a different stream's *visible* states. No rule IDs
        or generator knowledge are available here.
        """
        if (x.ndim!=3 or x.shape!=y.shape or q.shape!=truth.shape or len(x)!=len(q)
                or x.shape[-1]!=self.bits or q.shape[-1]!=self.bits or x.size(1)<8
                or q.size(1)<8 or not all((t.abs()==1).all() for t in (x,y,q,truth))):
            raise ValueError("Expected signed observations and independent feedback")
        if not distinct(torch.cat((x,q),1).reshape(-1,self.bits)):
            raise ValueError("Need disjoint lessons and checks")
        # No re-use of feedback across learning sessions.
        if self.replay:
            used = torch.cat([item["inputs"] for item in self.replay])
            if not distinct(torch.cat([used,torch.cat((x,q),1).reshape(-1,self.bits)])):
                raise ValueError("Repeated practice state across experiences")
        state = net.empty(len(x))
        strengths = []
        for a,b in zip(x.split(4,1), y.split(4,1),strict=True):
            state,expected = net.observe(state,a,b,table)
            strengths.append(expected)
        support = effect(x,y)
        half = q.size(1)//2
        probes = q[:,:half]
        target = effect(probes,truth[:,:half])
        # Calibrate each proposed component from practice only. A failed
        # parent can still supply a reliable partial solution.
        response,advice = net.predict_with_confidence(state,probes,table,core=False)
        cues = net.cues(probes,table,torch.zeros_like(state.context))
        slow = forecast(state.memory.slow,cues)
        score = lambda u: ((u>0)==(target>0)).float().mean(1)
        confident = advice.confidence.mean(1)
        assisted,stable,independent = score(response),score(slow),score(self.raw(probes))
        source = x.roll(-1,0)
        # Each teacher predicts another stream. Matching output behavior,
        # not episode identity, determines whether its suggestion is useful.
        answer = net.predict(state,source,table,core=False)
        durable = forecast(state.memory.slow,
                           net.cues(source,table,torch.zeros_like(state.context)))
        mentor = ((answer.tanh()+durable.tanh())*.5).roll(1,0)
        agreement = ((mentor>0)==(support>0)).float().mean(1)
        quality = ((assisted+stable)*.5*(.5+.5*confident)).roll(1,0)*agreement
        if getattr(net.writer,"observed_targets_only",False) or (len(x) == 1 and direct_writer(net.writer)):
            # The independent writer learns from observed transitions only.
            # A single archived stream cannot supply its own mentor either.
            agreement.zero_()
            quality.zero_()
        signs = torch.lerp(support,mentor,.40*quality[:,None]) if guided else support
        features = torch.stack([assisted,stable,independent,confident,agreement,
                  state.memory.protection.mean(-1),support.mean(1).abs(),
                  torch.stack(strengths).mean(0)[:,None].expand_as(stable),
                  (target*response).tanh().mean(1),quality],-1)
        hit = state.retrieval
        # Online eligibility uses only the observed readings, the writer
        # and pre-outcome confidence. Delayed feedback is reserved for sleep.
        live, live_advice = net.predict_with_confidence(state,x,table,core=False)
        live_slow = forecast(state.memory.slow,net.cues(x,table,torch.zeros_like(state.context)))
        def fit(pred):
            return ((pred>0)==(support>0)).float().mean(1)
        readiness = torch.stack([fit(live),fit(live_slow),fit(self.raw(x)),
                    live_advice.confidence.mean(1),agreement,features[...,5],
                    features[...,6],features[...,7],(live*support).tanh().mean(1),
                    agreement*fit(live_slow)],-1)
        return dict(inputs=torch.cat((x,q),1).reshape(-1,self.bits).clone(),
                    x=x.clone(),y=y.clone(),signs=signs,signals=features,
                    readiness=readiness,
                    probes=q[:,half:].clone(),correct=effect(q[:,half:],truth[:,half:]),
                    borrowed=int(hit.memories.sum()+hit.skills.sum()) if hit is not None else 0,
                    stream=state)

    def _ridge_delta(self, episodes, guided):
        """The original fitted update, for checkpoint comparisons."""
        x = torch.cat([e["x"] for e in episodes])
        target = torch.cat([e["signs"] for e in episodes])
        z = self.features(x).flatten(0,1)
        residual = (target*.125-self.raw(x)).flatten(0,1)
        # Use the smaller of the two equivalent ridge systems.
        dual = len(z)<z.size(1)
        gram = z@z.T if dual else z.T@z
        gram.diagonal().add_(.0005*len(z)+1e-4)
        delta = (z.T@torch.linalg.solve(gram,residual) if dual else
                 torch.linalg.solve(gram,z.T@residual)).T
        signals = torch.cat([e["signals"] for e in episodes])
        gate = self.policy(signals).squeeze(-1).sigmoid().mean(0)
        if guided:
            delta *= ((.4+gate)[:,None]/(1.+self.stability))
        return delta

    @torch.no_grad()
    def _step(self, episodes, rate, guided, *, writer=None, replay_mix=None, capture_live=None):
        if writer is None:
            writer = self.encoder.system.optimizer
        delta = (forecast_delta(self, writer, episodes, guided=guided, replay_mix=replay_mix,
                                capture_live=capture_live)
                 if direct_writer(writer)
                 else self._ridge_delta(episodes, guided))
        # Project back into the existing weights. Scale each step as a
        # whole to preserve the low-energy subspace under a hard bound.
        step = self.axes@delta * rate
        limit = .00025 if rate<.5 else .002
        step *= (limit/step.abs().amax().clamp_min(1e-8)).clamp_max(1.)
        before = self.head.weight.float().clone()
        after = (before+step).to(self.head.weight)
        outside = (after.float()-before).abs()>limit
        after[outside] = torch.nextafter(after[outside],self.head.weight[outside])
        if not torch.isfinite(after).all():
            raise FloatingPointError("Invalid consolidation update")
        self.head.weight.copy_(after)
        return float((after.float()-before).abs().amax()),delta

    def _history(self, record):
        # As a component becomes independent, fade out its borrowed teacher.
        history = [*self.replay, record]
        for item in history:
            independence = item["signals"][:,:,2]
            item["signs"] = torch.lerp(item["signs"],effect(item["x"],item["y"]),
                                       .5*independence[:,None])
        return history

    @torch.no_grad()
    def practice(self,net,table,x,y,q,truth,*,guided=True,sleep_steps=None):
        """Commit one batch. Distinct training checks supervise the policy.

        Call only after real observations, never during prediction, a
        hypothetical exploration, or a transfer exam. No automatic veto.
        """
        if net.encoder is not self.encoder or net.foundation is not self:
            raise ValueError("Wrong learner")
        if net.skills is None:
            raise ValueError("Bind an empty or existing practice library")
        direct = direct_writer(net.writer)
        if sleep_steps is None:
            sleep_steps = 1 if direct else 8
        if type(sleep_steps) is not int or not 1<=sleep_steps<=32:
            raise ValueError("Choose one to 32 replay steps")
        record = self.lesson(net,table,x,y,q,truth,guided=guided)
        state = record.pop("stream")
        checks,correct = record["probes"],record["correct"]
        def grade():
            return F.logsigmoid(24*self.raw(checks)*correct).mean(1)
        start = grade()
        initial = self.weights()
        online = dict(x=x,signs=effect(x,y),signals=record.pop("readiness"))
        predictor = []
        capture = predictor.append if hasattr(net.writer, "remember") else None
        live,_ = self._step([online],.12,guided,writer=net.writer,capture_live=capture)
        awake = grade()
        history = self._history(record)
        sleep = 0.
        # The neural writer's proposal can saturate the step bound. The old
        # eight high-rate passes were tuned for a fitted regression residual.
        # By default, budget one additional live-sized write, balancing the
        # new lesson against the whole archive regardless of its batch size.
        mix, rate = ("half", .12) if direct else (None, .93)
        direction = torch.zeros_like(self.stability)
        for _ in range(sleep_steps):
            magnitude,proposal = self._step(history,rate,guided,writer=net.writer,replay_mix=mix)
            sleep = max(sleep,magnitude)
            direction.add_(proposal)
        after = grade()
        credit = after-start
        if guided:
            # Per-output credit adjusts the shared extension of the writer.
            # Credit is for the completed step, not for the recalled answer.
            if direct_writer(net.writer):
                # The sleep trainer owns parameter optimization. The live
                # lesson and all its local consolidation passes remain no-grad.
                if net.writer.mode != "fixed":
                    record["credit"] = credit.detach().clone()
            else:
                self.reinforce(record["signals"],credit)
            importance = direction.abs()/direction.abs().amax(-1,keepdim=True).clamp_min(1.e-6)
            self.stability.mul_(.85).add_(importance*(credit.mean(0)>0).float()[:,None],alpha=.20)
        promotion = net.promote(state,table,q,truth)
        if net.transfer is not None:
            promotion["transfer_profiles"] = net.transfer.remember(state)
        if capture is not None:
            # Only the new observations feed these two history banks. Neither
            # teacher checks nor repeated passes through the archive count.
            live_predictor, = predictor
            net.writer.remember(state.memory, "world")
            net.writer.remember(live_predictor, "predictor")
        self.replay.append(record)
        return dict(method="direct_writer" if direct_writer(net.writer) else "ridge",
                    weights=int((self.weights()!=initial).sum()),live_max=live,sleep_max=sleep,
                    sleep_steps=sleep_steps,replay_mix=mix,max_total=float((self.weights()-initial).abs().max()),
                    live_gain=float((awake-start).mean()),sleep_gain=float((after-awake).mean()),
                    positive=int((credit>0).sum()),negative=int((credit<0).sum()),
                    replay_batches=len(history)-1,borrowed=record["borrowed"],
                    protected=float(self.stability.mean()),promotion=promotion)

    @torch.enable_grad()
    def reinforce(self,signals,credit):
        self.opt.zero_grad(set_to_none=True)
        logits = self.policy(signals.detach()).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits,(credit>0).float(),
                    weight=(8*credit.abs()).clamp(max=1.))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
