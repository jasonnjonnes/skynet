"""Local plasticity with different time scales for evidence, stability and learning."""
from dataclasses import replace

import torch
from torch import nn

from .hybrid_writer import HybridWriter
from .subconscious import Decision, Synapses


class GroupControl(nn.Module):
    """Direct connections into the existing four overlapping writer groups.

    A full set of directed inter-region strengths is shared across blocks.
    Each group contributes its two firing levels and incoming drive directly
    to the existing plasticity controls. No subject keys or matching rules.
    """

    def __init__(self, groups):
        super().__init__()
        from .custom import REGIONS
        if type(groups) is not int or groups < 1:
            raise ValueError("Positive number of groups required")
        n = len(REGIONS)
        self.regions, self.groups = n, groups
        # Rows are destinations. Omit within-region links altogether.
        self.edges = nn.Parameter(torch.zeros(n*groups,(n-1)*groups))
        self.modulation = nn.Parameter(torch.zeros(n,groups,3,4,18))

    def initial_links(self, batch):
        n,g = self.regions,self.groups
        ids = torch.arange(n,device=self.edges.device).repeat_interleave(g)
        cross = ids[:,None] != ids[None,:]
        # Same bounds as the existing event_feedback update.
        weights = self.edges.new_zeros(n*g,n*g).masked_scatter(cross,.25*self.edges.tanh())
        return weights.expand(batch,-1,-1)

    def forward(self, groups, membership):
        if groups.ndim!=4 or groups.shape[1:]!=(self.regions,self.groups,3):
            raise ValueError("Expected firing and incoming drive per region and group")
        # Every physical group has its own trainable connection to each
        # controller output. Speech already has one writer row per region.
        drive = torch.einsum("brgc,rgcma->brma",groups.float(),self.modulation)
        if len(membership)==len(groups)*self.regions:
            drive = drive.flatten(0,1)
        elif len(membership)==len(groups):
            drive = drive.sum(1)
        else:
            raise ValueError("Writer batch does not match regional activity")
        return torch.bmm(membership,drive).tanh()


class Adaptation(nn.Module):
    """Condition the inherited gates on error history, per output and soft group."""

    def __init__(self):
        super().__init__()
        self.gates = nn.Sequential(nn.Linear(22,48), nn.SiLU(),
                                   nn.Linear(48,32), nn.SiLU(), nn.Linear(32,18))
        self.persistence = nn.Sequential(nn.Linear(8,16), nn.SiLU(), nn.Linear(16,3))
        with torch.no_grad():
            for head in (self.gates[-1],self.persistence[-1]):
                head.bias.zero_()
                head.weight.mul_(.2)

    def forward(self, stats, signals, membership):
        pooled = (membership.mT @ stats)/membership.sum(1).unsqueeze(-1).clamp_min(1.e-6)
        return self.gates(torch.cat((stats,signals,membership@pooled),-1))


class WriterExpansion(nn.Module):
    """Shared residual policy over local history and the four learned groups.

    Only the readout starts at zero. The first update can learn a readout
    and subsequent updates can refine all three hidden layers. No per-task
    weights or new persistent state accompany the extra capacity.
    """
    def __init__(self, width):
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError("Expected a positive writer expansion width")
        self.width = width
        self.layers = nn.Sequential(
            nn.Linear(84,width), nn.SiLU(),
            nn.Linear(width,width), nn.SiLU(),
            nn.Linear(width,width), nn.SiLU(),
            nn.Linear(width,18))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, signals, history, stats, extra, membership, modulation):
        # Pool within each device, never across examples in a batch.
        local = torch.cat((history,stats),-1)
        group = (membership.mT @ local) / membership.sum(1).unsqueeze(-1).clamp_min(1.e-6)
        inputs = torch.cat((signals,local,extra,membership,membership @ group,modulation),-1)
        return self.layers(inputs).tanh()


class MetaWriter(HybridWriter):
    """One optimizer with separate sensory, speech and predictor histories.

    Strategy[:16] retains the independent hybrid's threshold and recurrent state.
    The next eight track short and intermediate conflict, error, agreement,
    long-run energy, local stability, and two signed feedback rates.
    """
    architecture = "serena-metaplastic-1"
    MODES = ("hybrid",)

    def __init__(self):
        super().__init__()
        self.context = 24
        # Keep historical checkpoints reproducible. New trials can remove
        # the final saturation without changing the upstream control gates.
        self.uncapped = False
        self.plasticity_recorder = None
        self.adaptation = Adaptation()
        self.group_control = None
        self.expansion = None
        # Each region/output stores a threshold, statistics and protection.
        self.register_buffer("speech_profile",torch.zeros(6,8,9+12))
        self.register_buffer("world_profile",torch.zeros(1,12,9+79))
        self.register_buffer("predictor_profile",torch.zeros(1,12,9+1))

    def enable_groups(self, groups):
        if self.expansion is not None:
            raise ValueError("Enable group connections before expanding the writer")
        if self.group_control is not None:
            raise ValueError("Writer already has group connections")
        self.group_control = GroupControl(groups).to(self.speech_profile)
        return self.group_control

    def expand(self, width):
        if self.expansion is not None:
            raise ValueError("Writer already has an expansion")
        self.expansion = WriterExpansion(width).to(self.speech_profile)
        return self.expansion

    @classmethod
    def from_hybrid(cls, writer):
        if type(writer) is not HybridWriter or writer.mode != "hybrid":
            raise ValueError("Expected the independent hybrid controller")
        with torch.device("cpu"):
            result = cls()
        result.controller.load_state_dict(writer.controller.state_dict(),strict=True)
        return result

    @staticmethod
    def _base(state):
        return replace(state,strategy=state.strategy[...,:16])

    def carry(self,state):
        """Differentiable reset. No cues, traces, GRU state or fast edits."""
        clean = state.reset_to_slow()
        stats = state.strategy[...,16:]
        medium,long,retain = self.adaptation.persistence(stats).sigmoid().split(1,-1)
        med = stats[...,1:3]*(.10+.55*medium)
        durable = stats[...,3:]*(.75+.25*long)
        threshold = (.35*state.strategy[...,:1]+.65*stats[...,4:5])*(.5+.5*long)
        strategy = torch.cat((threshold,clean.strategy[...,1:17],med,durable),-1)
        return replace(clean,strategy=strategy,protection=state.protection*(.25+.65*retain))

    def _bank(self,state,kind):
        if kind not in ("speech","world","predictor"):
            raise ValueError("Unknown plasticity profile")
        bank = getattr(self,kind+"_profile")
        batch,outputs,inputs = state.fast.shape
        if (not batch or batch%len(bank) or outputs>bank.size(1) or
                (kind!="predictor" and inputs>bank.size(2)-9)):
            raise ValueError("Plasticity coordinates do not match the profile")
        return bank[:,:outputs,:9+(1 if kind=="predictor" else inputs)]

    def prime(self,state,kind):
        """Load an independent profile copy without retrieving any weights."""
        profile = self._bank(state,kind)
        data = profile.repeat(len(state.fast)//len(profile),1,1)
        strategy = torch.cat((data[...,:1],state.strategy[...,1:16],data[...,1:9]),-1)
        return replace(state,strategy=strategy,protection=data[...,9:].expand_as(state.fast).clone())

    @torch.no_grad()
    def remember(self,state,kind):
        """Publish once after a real lesson, averaging across parallel rows."""
        bank = self._bank(state,kind)
        carried = self.carry(state)
        guard = carried.protection
        if kind == "predictor":
            guard = guard.mean(-1,keepdim=True)
        values = torch.cat((carried.strategy[...,:1],carried.strategy[...,16:],guard),-1)
        values = values.reshape(-1,*bank.shape).mean(0)
        if not values.isfinite().all():
            raise FloatingPointError("Invalid committed history")
        bank.copy_(values)

    @staticmethod
    def drives(pre,post,predicted,threshold):
        # Use graded local activity, even for binary teaching signals.
        gap = post-predicted
        return (pre*post, -pre*predicted*(.5*gap.abs()), pre*(.5*gap),
                pre*predicted*(predicted.abs()-threshold))

    @torch.no_grad()
    def observe(self,state,cue,outcome,*,groups=None):
        if groups is None:
            return self(state,cue,outcome)
        return self(state,cue,outcome,groups=groups)

    def forward(self,state,cue,outcome,*,groups=None,support=None):
        if (cue.ndim!=2 or outcome.ndim!=2 or len(cue)!=len(outcome)
                or state.fast.shape!=(len(cue),outcome.size(1),cue.size(1))
                or state.strategy.shape!=(*state.fast.shape[:2],self.context)):
            raise ValueError("Expected aligned cues, observations and metaplastic state")
        w = state.fast
        x,y = cue[:,None,:],outcome.detach()[...,None].clamp(-1.,1.)
        pred = (w @ cue[...,None]).tanh()
        prior = (state.slow @ cue[...,None]).tanh()
        theta = state.strategy[...,:1].clamp(0.,1.5)
        stats = state.strategy[...,16:]
        short,medium,error,trust,energy,stable,bad,good = stats.split(1,-1)
        count = state.count+1
        evidence = state.evidence + x*y
        local, mass = (evidence,count) if support is None else support
        reliability = (local/mass).abs().clamp_max(1.)
        gap = .5*(y-pred).abs()
        contradiction = (-prior*y).clamp_min(0.)
        conflict = (-pred*y).clamp_min(0.)
        consistency = (state.trace*x*y).mean(-1,keepdim=True).clamp(-1.,1.)
        signals = torch.cat((pred,y,2*gap,theta,reliability.mean(-1,keepdim=True),
                             reliability.amax(-1,keepdim=True),state.trace.abs().mean(-1,keepdim=True),
                             state.protection.mean(-1,keepdim=True),w.square().mean(-1,keepdim=True),
                             mass.reciprocal().expand_as(y)),-1)
        history, base = self.controller(self._base(state),signals)
        membership = self.controller.membership(history).softmax(-1)
        extra = torch.cat((gap,conflict,contradiction,prior,consistency,short-medium),-1)
        mod = self.adaptation(stats,extra,membership)
        if groups is not None:
            if self.group_control is None:
                raise ValueError("Group signals require a connected writer")
            mod = mod+self.group_control(groups,membership)
        if self.expansion is not None:
            mod = mod+self.expansion(signals,history,stats,extra,membership,mod)
        controls = base+mod[...,:12]
        mix = controls[...,:4].softmax(-1).split(1,-1)
        rate,retention,adaptation,competition,stability,capture,scaling = (
            controls[...,4:11].sigmoid().split(1,-1))
        sensitivity,release,reopen,forget,bias,decay = mod[...,12:].sigmoid().split(1,-1)

        # A single bad outcome is weaker evidence than repeated local conflict.
        shock = .5*(conflict+contradiction)
        sustained = short*contradiction
        urgency = (shock*(.12+short+bad)+sustained).clamp_max(1.)
        plastic = rate*(.70+.60*sensitivity)+sensitivity*urgency
        if self.plasticity_recorder is not None:
            self.plasticity_recorder(plastic.detach())
        if not self.uncapped:
            plastic = plastic.clamp_max(1.)
        guard = state.protection*(1.-release*urgency)
        share = ((4.+10.*competition)*reliability.square()).softmax(-1)
        susceptibility = (1.-guard)*share
        strength = plastic*susceptibility
        terms = self.drives(x,y,pred,theta)
        drive = sum(a*b for a,b in zip(mix,terms,strict=True))
        damping = mix[0]*y.square()*w
        balance = .05*scaling*(.25-theta)*w
        # A conflicting active direction can weaken. No change mask is supplied.
        opposed = (-w*x*y).clamp(0.,1.)
        weaken = forget*urgency*opposed*(1.-guard)
        fast = self._bounded(w,strength*(drive-damping)+susceptibility*balance-weaken*w)

        fade = (.50+.48*retention)*(1.-reopen*urgency)
        trace = fade*state.trace+(1.-fade)*x*y
        target = ((.8+.7*bias)*(.8*pred.square()+.2*energy)).clamp_max(1.5)
        threshold = theta+(.02+.20*adaptation)*(target-theta)
        confidence = (pred*y).clamp_min(0.)
        protection = guard+(.03+.14*decay)*(stability*reliability.square()*(.5+.5*confidence)-guard)
        priority = (capture*reliability*(1.+reopen*urgency)).clamp_max(1.)
        # Time constants measured in observations, not wall time.
        new_stats = torch.cat((.4*short+.6*shock,.84*medium+.16*shock,
                    .88*error+.12*gap,.97*trust+.03*confidence,
                    .98*energy+.02*pred.square(),.96*stable+.04*protection.mean(-1,keepdim=True),
                    bad*.94,good*.97),-1)
        strategy = torch.cat((threshold,history,new_stats),-1)
        updated = Synapses(fast,state.slow,protection,trace,evidence,strategy,count)
        return updated,Decision(controls[...,11].tanh(),strength,protection,priority)

    def feedback(self,state,signed_error,*,trace=None):
        result = super().feedback(self._base(state),signed_error,trace=trace)
        signed = torch.as_tensor(signed_error,device=state.fast.device,dtype=state.fast.dtype)
        signed = signed.detach().clamp(-1.,1.)[...,None].expand_as(state.strategy[...,:1])
        negative,positive = state.strategy[...,-2:].split(1,-1)
        stats = torch.cat((state.strategy[...,:-2],
                           negative+.2*((-signed).clamp_min(0.)-negative),
                           positive+.05*(signed.clamp_min(0.)-positive)),-1)
        return replace(result,strategy=stats)

    def consolidate(self,state,decision):
        alarm = state.strategy[...,16:17]
        opposite = (-state.fast*state.slow).clamp(0.,1.)
        eligible = state.trace.abs().clamp_max(1.)*decision.priority
        fraction = -torch.expm1(-2.*eligible*(1.-state.protection)*(1.+alarm*opposite))
        return replace(state,slow=state.slow+fraction*(state.fast-state.slow))
