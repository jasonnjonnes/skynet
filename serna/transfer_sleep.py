"""Delayed credit for using another skill on a later, independently observed task."""
from dataclasses import replace
import torch
from torch.nn import functional as F

from .hybrid_comparison import _write
from .subconscious import effect, features, forecast
from .transfer_panels import panel


def _objective(module, binding, local, query, truth):
    """Pair identical reads with and without the proposed relation.

    Grade a proposal using future practice observations unavailable at binding.
    The second head learns to predict useful versus interfering applications.
    """
    combined = module.blend(binding,local,query)
    naive = F.softplus(-local*truth).mean(1)
    cost = F.softplus(-combined*truth).mean(1)
    benefit = naive.detach()-cost
    raw = forecast(binding.weights,features(query))
    # Calibrate against the full proposal, independent of its admission level.
    advantage = naive.detach()-F.softplus(-3.*raw.detach()*truth).mean(1)
    weight = (binding.gain.detach()>0).float()
    signal = (advantage.detach()*5.).tanh()
    importance = binding.fit/binding.gain.clamp_min(1e-6)
    credit = (importance-(.5+.5*signal)).square()
    regret = (-benefit).relu()
    return ((cost+.5*regret+.10*credit)*weight).sum()/weight.sum().clamp_min(1.)


def paired_loss(module, writer, seed, n=4):
    """Rehearse paired tasks in the public sensor basis, without the core.

    No family labels, role assignments, active-output masks, or pair identities
    enter the learner. Zeroed target memory excludes previous local solutions.
    """
    sample = panel(int(seed),n,exam=False,bits=module.bits)
    device = module.roles.device
    a,b,x,y,q,t = [v.to(device) for v in (sample.source_x,sample.source_y,
                    sample.target_x,sample.target_y,sample.queries,sample.truth)]
    binding = module.start(module.encode(a,b))
    cues = features(x)
    state = writer.empty(len(x),module.bits,cues.size(-1))
    losses = []
    for i in range(12):
        binding = module.feedback(binding,forecast(state.fast,cues[:,i:i+1]),
                                  x[:,i:i+1],y[:,i:i+1])
        state = _write(writer,state,cues[:,i],effect(x[:,i],y[:,i]),(i+1)%4==0)
        if i+1 in (2,4,6,8,12):
            binding = module.bind(binding,x[:,:i+1],y[:,:i+1],state)
            local = forecast(state.fast,features(q))
            losses.append(_objective(module,binding,local,q,t))
    return torch.stack(losses).mean()


def replay_loss(net, table, earlier, later):
    """Bind an actual prior lesson to a subsequent one without access to its checks."""
    module = net.transfer
    x,y = later["x"],later["y"]
    roles = module.encode(earlier["x"],earlier["y"]).flatten(0,1)
    state = replace(net.empty(len(x)),binding=module.start(roles[None].expand(len(x),-1,-1)))
    # Exclude the existing bank during review. It may already contain this lesson.
    # Reconstruct the learner from visible support only.
    cues = features(x)
    memory = net.writer.empty(len(x),net.bits,cues.size(-1))
    binding = state.binding
    lengths = {4,8,min(x.size(1),16)}
    losses = []
    q,t = later["probes"],later["correct"]
    for i in range(min(x.size(1),16)):
        binding = module.feedback(binding,forecast(memory.fast,cues[:,i:i+1]),x[:,i:i+1],y[:,i:i+1])
        memory = _write(net.writer,memory,cues[:,i],effect(x[:,i],y[:,i]),(i+1)%4==0)
        if i+1 in lengths:
            local = replace(state,memory=memory)
            relation,concepts = net.concepts(memory,local.context)
            local = replace(local,relation=relation,concepts=concepts)
            binding = module.bind(binding,x[:,:i+1],y[:,:i+1],memory,concepts,local.context)
            logits = net._read(local,q,net.cues(q,table,local.context),core=False,transfer=False)
            losses.append(_objective(module,binding,logits,q,t))
    return torch.stack(losses).mean()


def review(net, table, opt, seed):
    """Train through the shared writer and the transfer extension during sleep."""
    opt.zero_grad(set_to_none=True)
    loss = paired_loss(net.transfer,net.writer,seed,n=2)
    history = list(net.foundation.replay) if net.foundation is not None else []
    if len(history)>1:
        loss = .65*loss+.35*replay_loss(net,table,history[-2],history[-1])
    if not loss.isfinite():
        raise FloatingPointError("Nonfinite cross-task practice")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    net.transfer.reviews.add_(1)
    return dict(loss=loss.item(),grad_norm=float(norm),seed=seed,replayed_pair=len(history)>1)
