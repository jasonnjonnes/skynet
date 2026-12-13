"""Persistent regional experience, shared relational memory and active inquiry.

One row represents a local device. An attached library can reinstate approved
slow weights across sessions. No exam outcome is an input here.
"""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .circuit_experience import attenuate
from .context_memory import ContextMemory
from .custom import Event, SerenaState, REGIONS
from .language import _precision
from .neural_verifier import NeuralVerifier, Trace
from .subconscious import Synapses, effect, features, forecast
from .verification import evidence
from .verification_cases import observed_score
from .world_drive import WorldDrive
from .world_skills import Experience, WorldSkills, Retrieval
from .skill_circuits import SkillCircuits, gate_loss
from .transfer import Binding


class Concepts(nn.Module):
    """Learn reusable descriptors of relationships from unlabeled observations.

    The same bank serves all buttons, sensor pairs, output bits and tasks.
    No assignments to a pair, prototype, or kind of law are supplied.
    """
    def __init__(self, bits, width=12, slots=16):
        super().__init__()
        i, j = torch.triu_indices(bits, bits, 1)
        self.register_buffer("columns", torch.stack((
            torch.zeros_like(i), i+1, j+1, torch.arange(len(i))+bits+1), 1))
        self.embed = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, width))
        self.keys = nn.Parameter(torch.randn(slots, width))
        self.values = nn.Parameter(.2*torch.randn(slots, width))
        self.decode = nn.Linear(2*width, 5)

    def forward(self, memory, context):
        mean = memory.evidence / memory.count.clamp_min(1)
        def select(x):
            return x[..., self.columns]
        rows = select(mean)
        c = context[:, None, None, :4].expand_as(rows)
        z = self.embed(torch.cat([rows, select(memory.fast).tanh(),
                                  select(memory.slow).tanh(), c], -1))
        weights = (5 * F.normalize(z, dim=-1) @ F.normalize(self.keys, dim=-1).T).softmax(-1)
        concept = weights @ self.values
        read = self.decode(torch.cat([z, concept], -1))
        # Soft competition, with a common output basis for arbitrary pairs.
        votes = read[..., :4].tanh() * read[..., 4:].softmax(-2)
        index = self.columns.flatten().expand(*rows.shape[:2], -1)
        matrix = torch.zeros_like(mean).scatter_add(-1, index, votes.flatten(-2))
        return matrix, concept.mean(2)


@dataclass
class Stream:
    memory: Synapses
    native: SerenaState
    monitor: Trace
    context: torch.Tensor
    relation: torch.Tensor
    concepts: torch.Tensor
    depth: torch.Tensor
    events: int = 0
    experience: Experience | None = None
    retrieval: Retrieval | None = None
    binding: Binding | None = None
    working: ContextMemory | None = None


class WorldLearner(nn.Module):
    """Small trainable interface to a shared, independently checkpointed core."""
    def __init__(self, encoder, writer):
        super().__init__()
        self.encoder = encoder
        self.writer = writer
        self.bits = encoder.bits
        self.nfeatures = 1 + self.bits*(self.bits+1)//2
        self.concepts = Concepts(self.bits)
        self.drive = WorldDrive()
        self.communication = nn.Sequential(
            nn.Linear(4*len(REGIONS)+12, 32), nn.SiLU(), nn.Linear(32, 8), nn.Tanh())
        self.sensory_mix = nn.Parameter(torch.tensor(-2.))
        self.relation_mix = nn.Parameter(torch.tensor(-1.))
        self.skills = None
        self.foundation = None
        self.transfer = None
        # All branches migrating the same checkpoint start with the same
        # additional layers. Small CPU fixtures use a reduced recurrent width.
        core = encoder.system.model
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(773611)
            self.verifier = NeuralVerifier(core.verifier, width=1280 if core.config.width >= 1024 else 32)
            self.circuits = SkillCircuits()

    recall_loss = staticmethod(gate_loss)

    def enable_core_learning(self):
        """Bind the native forecast to this world. No saved responses needed."""
        from .concept_learning import ConceptLearning
        if self.foundation is None:
            self.encoder.capture_reflection = True
            if getattr(self.encoder,"reflection",None) is None:
                self.encoder.refresh()
            self.foundation = ConceptLearning(self)
        return self.foundation

    def learn_experience(self, table, x, observed, checks, outcomes, *, guided=True):
        """Train on completed observations and delayed feedback, never on an exam."""
        from .continual_sleep import consolidate_experience
        return consolidate_experience(self,table,x,observed,checks,outcomes,guided=guided)

    def bind_library(self, table, *, path=None, space=None, minimum=4):
        """Attach an expandable bank for subsequent observations and sleep."""
        if space is None:
            from .skill_checkpoint import world_space
            space = world_space(self,table)
        self.skills = (WorldSkills(space,minimum=minimum) if path is None else
                       WorldSkills.load(path,space,minimum=minimum))
        return self.skills

    def promote(self, state, table, q, observed):
        if self.skills is None:
            raise ValueError("Bind the library before sleep")
        return self.skills.promote(self,state,table,q,observed)

    def save_library(self, table, path):
        """Checkpoint an in-training bank with the current post-sleep learner.

        Practice changes both sensory cues and the writer. Bind active entries
        to this exact endpoint. The old file stays valid for its own learner.
        Retrieval still re-tests every candidate against new observations.
        """
        from .skill_checkpoint import world_space
        if self.skills is None:
            raise ValueError("No active skill library")
        endpoint = self.skills.rebind(world_space(self,table))
        endpoint.save(path)
        self.skills = endpoint
        return endpoint.space

    def empty(self, batch, *, infer_context=False, associate=False):
        if associate and not infer_context:
            raise ValueError("Sensory associations require context inference")
        memory = self.writer.empty(batch, self.bits, self.nfeatures)
        if hasattr(self.writer, "prime"):
            # Only the learning strategy crosses subjects. The world, its
            # answers and pending feedback all start empty.
            memory = self.writer.prime(memory, "world")
        zeros = memory.fast.new_zeros
        blank = zeros(batch,0,self.bits)
        collect = self.skills is not None or self.foundation is not None or self.transfer is not None
        if infer_context and (not collect or not hasattr(self.writer,"adaptation")):
            raise ValueError("Context inference requires a metaplastic writer and experience history")
        experience = Experience(blank,blank) if collect else None
        return Stream(memory, self.encoder.system.model.initial_state(batch),
                      Trace(self.verifier.initial(batch), zeros(batch, 24)),
                      zeros(batch, 8), zeros(memory.fast.shape),
                      zeros(batch, self.bits, 12), zeros(batch),experience=experience,
                      binding=self.transfer.recall(batch) if self.transfer is not None else None,
                      working=ContextMemory.empty(memory,associate=associate) if infer_context else None)

    def transfer_from(self, source):
        """Start a fresh session using only an observed source's compressed skill."""
        if self.transfer is None or source.experience is None:
            raise ValueError("A transfer-enabled learner and observed source are required")
        x,y = source.experience.x,source.experience.y
        roles = self.transfer.encode(x,y)
        binding = self.transfer.start(roles,getattr(source.native,"pathways",None))
        return replace(self.empty(len(x)), binding=binding)

    def cues(self, x, table, context):
        """Keep the public signal and learn a bounded regional residual."""
        raw = features(x)
        codes = ((x > 0).long() << torch.arange(self.bits, device=x.device)).sum(-1)
        gate = (.5 * (self.sensory_mix + context[:, :1]).sigmoid())[:, None]
        return raw + gate * (table[codes] - raw).tanh()

    def matrix(self, state, slow=False):
        w = state.memory.slow if slow else state.memory.fast
        mix = (self.relation_mix + state.context[:, 1]).sigmoid()
        local = w + mix[:, None, None] * state.relation
        hit = state.retrieval
        if not slow and hit is not None and hit.strength is not None:
            local = torch.lerp(local,hit.weights,hit.strength[...,None])
        if not slow and state.working is not None and state.working.recalled is not None:
            cue = state.working.recalled
            local = torch.lerp(local,cue.weights,cue.strength[...,None])
        return local

    def _read(self,state,x,cues,slow=False,*,core=True,transfer=True):
        local = forecast(self.matrix(state,slow),cues)
        if core and self.foundation is not None:
            local = self.foundation.blend(state,x,local)
            # With no transcript the foundation supplies just the prior.
            # Let a real reminder influence ordinary forecasts and the next
            # experiment even in a session restored from associations alone.
            if (not slow and self.foundation.enabled and state.working is not None
                    and state.working.recalled is not None
                    and (state.experience is None or not state.experience.x.size(1))):
                hit = state.working.recalled
                local = torch.lerp(local, forecast(hit.weights, cues), hit.strength[..., None])
        if transfer and not slow and self.transfer is not None and self.transfer.enabled:
            return self.transfer.blend(state.binding,local,x)
        return local

    def predict(self, state, x, table, *, core=True):
        return self._read(state,x,self.cues(x,table,state.context),core=core)

    def _prior(self, state, cues, x, *, core=True):
        fast = self._read(state,x,cues,core=core)
        slow = self._read(state,x,cues,True,core=core)
        return fast, slow, self._confidence(state, fast, slow)

    def _confidence(self, state, fast, slow):
        """Score predictions before a real observation or a sensory inquiry."""
        with torch.no_grad():
            mem = state.working if state.working is not None else state.memory
            frequency = mem.evidence[:,:,0] / mem.count.squeeze(-1).clamp_min(1)
            fields = torch.stack((fast.tanh(), slow.tanh(), fast.abs().log1p(), slow.abs().log1p(),
                                  (fast-slow).abs().log1p(), (fast > 0).eq(slow > 0).float(),
                                  frequency[:,None].expand_as(fast), (fast == 0).float(),
                                  fast.abs().sigmoid()), -1)
        return self.verifier.predict(state.monitor.hidden, fields, state.monitor.regions)

    @torch.no_grad()
    def predict_with_confidence(self, state, x, table, *, core=True):
        """Read-only forecasts, including the concept contribution, before observing an outcome."""
        fast, _, prediction = self._prior(state, self.cues(x, table, state.context),x,core=core)
        return fast, prediction

    def _communicate(self, state, x, observed, pred, conflict, error):
        """The writer's prior prediction and actual outcome return to the core.

        Each event is one intervention or one batch of simultaneous readings.
        Persistent recurrence, neural memory and feedback traces are per row.
        """
        core = self.encoder.system.model
        def event_inputs(values):
            ids = ((values > 0).long() << torch.arange(self.bits, device=x.device)).sum(-1)
            return self.encoder.inputs[ids].squeeze(-2)
        predicted = torch.where(pred > 0, -x, x)
        prior, actual = event_inputs(predicted), event_inputs(observed)
        signals = event_inputs(x) + .5 * (actual - prior)
        # Preserve order and distinguish an incorrect forecast from a new state.
        inputs = torch.stack([signals, actual], 2).flatten(1, 2)
        events = torch.full(x.shape[:1], Event.OUTCOME, device=x.device)
        def consider(logits, draft, valid, iteration):
            return logits + 2. * conflict[:, None].to(logits)
        with _precision(x.device):
            step = core.observe_inputs(inputs, events, state.native, handoff="auto",
                                       amend_decision=consider)
        if getattr(self.writer, "mode", "legacy") != "legacy":
            # Each output's contribution is estimated from the change in the
            # public embedding when that bit alone flips. No task wiring.
            flip = 1 - 2*torch.eye(self.bits, device=x.device)
            variants = event_inputs(predicted[:, :, None] * flip)
            influence = (variants - prior[:, :, None]).unflatten(-1, (len(REGIONS), -1))
            weights = influence.float().norm(dim=-1)
            weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-8)
            regional = (weights * error[..., None]).sum(2)
            native = core.event_feedback(state.native, step, regional.repeat_interleave(2, 1))
        else:
            native = core.apply_feedback(step.state, error.mean((1, 2)))
        # Every region contributes to the next writer update. Regional identity
        # is kept when compressing channels, without a separate routing network.
        summary = step.hidden[:, -1].float().reshape(len(x), len(REGIONS), 4, -1).mean(-1)
        groups = None
        if getattr(self.writer,"group_control",None) is not None:
            # One input/outcome pair per observation. Preserve each neuron
            # group and keep later readings out of earlier writer decisions.
            groups = torch.stack(step.group_signals(),-1).unflatten(1,(-1,2)).mean(2)
        return native, summary.flatten(1), step.reasoning.depth.float().mean(1), groups

    def observe(self, state, x, observed, table, *, before_recall=None, train_core=False,
                local_update=None):
        """Assimilate readings and optionally expose the paired pre-recall state."""
        if observed is None:
            # Perception without a subsequent outcome can evoke a transient
            # association but cannot count as practice or update the writer.
            if (state.working is None or state.working.associations is None
                    or x.ndim!=3 or x.size(-1)!=self.bits):
                raise ValueError("Sensory-only input requires an associative stream")
            recall = state.working.associations.evoke(x)
            return replace(state,working=replace(state.working,recalled=recall)),recall.strength
        if (x.ndim != 3 or x.shape != observed.shape or x.size(-1) != self.bits
                or len(x) != len(state.context) or not x.size(1)):
            raise ValueError("Expected aligned visible states and observations")
        a = self.cues(x, table, state.context)
        pred, slow, prior = self._prior(state, a, x)
        b = effect(x, observed)
        correct = (pred > 0).eq(b > 0).float()
        error = correct - prior.confidence.detach()
        conflict = ((pred > 0) != (slow > 0)).float().mean((1, 2))
        with torch.set_grad_enabled(train_core and torch.is_grad_enabled()):
            native, feedback, depth, groups = self._communicate(state, x, observed, pred, conflict, error)
        context = self.communication(torch.cat([feedback, state.concepts.mean(1)], -1))
        candidate = state.memory
        working = state.working
        if working is not None:
            working,support = working.advance(state.experience,a,b)
        if local_update is None:
            estimates = []
            for index,(cue, target, signed, response) in enumerate(zip(
                    a.unbind(1), b.unbind(1), error.unbind(1), pred.detach().unbind(1), strict=True)):
                options = {} if groups is None else dict(groups=groups[:,index])
                if working is not None:
                    options["support"] = support[index]
                candidate, decision = self.writer(candidate, cue, target, **options)
                if getattr(self.writer, "mode", "legacy") != "legacy":
                    # The predictions for a window share the original pre-write state.
                    # New labels and intervening writes must not manufacture eligibility.
                    joint = response.tanh()[..., None] * cue.detach()[:, None, :]
                    tag = .5 * (state.memory.trace + joint)
                    candidate = self.writer.feedback(candidate, signed, trace=tag)
                estimates.append(decision.expected_gain)
            candidate = self.writer.consolidate(candidate, decision)
            estimated = torch.stack(estimates).mean((0,2))
        else:
            # Isolate the local update rule. Both paths retain the same
            # verifier, history, regional feedback, concepts and associations.
            candidate, estimated = local_update(candidate, a, b)
        experience = None
        if self.skills is not None or self.foundation is not None or self.transfer is not None:
            old = state.experience
            if old is None:
                raise ValueError("Begin a fresh stream after binding a library")
            experience = Experience(torch.cat((old.x,x.detach()),1),torch.cat((old.y,observed.detach()),1))
            if self.skills is None or self.skills.compose:
                # The verifier should see the same grouped proposal that
                # receives subsequent practice credit, before any borrowing.
                fitter = working if working is not None else self.circuits
                candidate = fitter.compose(self,candidate,experience,table,context)
        with torch.no_grad():
            readings = (observed_score(w,a,b) for w in (state.memory.fast, candidate.fast,
                                                         state.memory.slow, candidate.slow))
            measurements = evidence(state.memory, candidate, *readings, variable=True)
        report = self.verifier.assess(state.monitor.hidden, prior, correct, feedback,
                                      measurements, writer_gain=estimated)
        # The writer keeps its candidate direction. Neither the forecast nor
        # the advisory score can reject, revert or authorize a transaction.
        rate = report.rates.mean(1).unsqueeze(-1)
        rate = (rate * (1+.08*context[:,2:3,None])).clamp(.60, 1.)
        memory = attenuate(state.memory, candidate, rate)
        view = (memory if working is None else
                replace(memory,evidence=working.evidence,count=working.count))
        relation, concepts = self.concepts(view, context)
        trace = Trace(report.hidden, feedback, report)
        result = Stream(memory, native, trace, context, relation, concepts,
                        state.depth+depth, state.events+1,working=working)
        if self.transfer is not None and self.transfer.enabled and state.binding is not None:
            # Signed feedback compares the two forecasts made before this event.
            local = self._read(state,x,a,transfer=False)
            binding = self.transfer.feedback(state.binding,local,x,observed)
            result.binding = self.transfer.bind(binding,experience.x,experience.y,memory,concepts,context)
            result.native = self.transfer.pathways(native,result.binding)
        if experience is not None:
            result.experience = experience
            if working is not None and working.associations is not None:
                links = working.associations.bind(experience.x,working.count,self.matrix(result))
                result.working = replace(working,associations=links)
            if before_recall is not None:
                before_recall(result)
        if self.skills is not None:
            result = self.skills.auto_recall(self,result,table)
        return result, estimated

    @torch.no_grad()
    def recollect(self, state, cue, table, inspect, *, policy, budget=1, cost=.001):
        """Recall a signed sensory event and optionally seek further details.

        The callback receives only requesting rows and one sensor per row.
        The returned state feeds ordinary options, predict and observe.
        """
        from .recall_inquiry import explore
        return explore(self, state, cue, table, inspect, policy, budget, cost)

    def options(self, state, candidates, table):
        if getattr(self,"inquiry_value",None) is not None:
            _, gains = self.inquiry_value.options(self,state,candidates,table)
        else:
            _, gains = self.drive(state.memory, self.cues(candidates, table, state.context))
        # Preserve the option of stopping and the learned policy's mean
        # valuation. An uncertain but unlearnable option earns little bonus.
        _, prediction = self.predict_with_confidence(state, candidates, table)
        familiarity, uncertainty, potential = prediction.prospects.unbind(-1)
        priority = potential * (1 + .25*(uncertainty-familiarity))
        gains = gains + .02*(priority-priority.mean(1,keepdim=True))
        disagreement = self.disagreement(state,candidates,table)
        if disagreement is not None:
            gains = gains + .02*(disagreement-disagreement.mean(1,keepdim=True))
        return F.pad(gains/.01, (0,1)), gains

    @torch.no_grad()
    def disagreement(self,state,candidates,table):
        hit = state.retrieval
        extra = (self.transfer.disagreement(state.binding,candidates)
                 if self.transfer is not None and self.transfer.enabled else None)
        if hit is None or hit.hypotheses is None:
            return extra
        old = hit.disagreement(self.cues(candidates,table,state.context),state.memory.fast)
        return old if extra is None else old+extra

    @torch.no_grad()
    def investigate(self, state, candidates, observe, *, budget, table=None):
        """Run a single local stream. The environment only sees chosen requests.

        The caller can offer remaining or previously visited configurations on
        a later tick. Stopping spends no observations and preserves the stream.
        """
        if (candidates.ndim != 2 or candidates.size(-1) != self.bits
                or len(state.context) != 1 or type(budget) is not int or budget < 0):
            raise ValueError("Expected one stream, [choices, sensors] and a nonnegative budget")
        if table is None:
            table = self.encoder.refresh().cues
        remaining = list(range(len(candidates)))
        actions = []
        for _ in range(min(len(remaining),budget)):
            logits,_ = self.options(state,candidates[remaining][None],table)
            if not logits.isfinite().all():
                raise FloatingPointError("Nonfinite investigation value")
            selected = int(logits[0].argmax())
            if selected == len(remaining):
                return state, actions, True
            position = remaining.pop(selected)
            x = candidates[position]
            y = observe(x.clone())
            if (not isinstance(y,torch.Tensor) or x.shape != y.shape or x.device != y.device
                    or not (y.abs()==1).all()):
                raise ValueError("An observation must be a signed sensor vector")
            state,_ = self.observe(state,x[None,None],y.to(x)[None,None],table)
            actions.append(position)
        return state, actions, False
