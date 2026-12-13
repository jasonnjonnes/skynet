"""A neural association readout over full, unsegmented regional token sequences."""
import torch
from torch import nn
from torch.nn import functional as F


def reverse_valid(x, mask):
    """Reverse each valid prefix, leaving right padding at the end."""
    idx = mask.sum(1,keepdim=True) - 1 - torch.arange(x.size(1),device=x.device)
    return x.gather(1,idx.clamp_min(0)[...,None].expand_as(x))*mask[...,None]


class AssociationReader(nn.Module):
    """Shared key space and bidirectional recurrent values for a completed event.

    Input is token activations and padding masks only. There are no word IDs,
    hand-selected spans, sentence boundaries, or supplied entity alignments.
    """
    def __init__(self, width=1536, size=48):
        super().__init__()
        self.encode = nn.Linear(width, size, bias=False)
        self.keys = nn.Linear(width, size, bias=False)
        self.forward_scan = nn.GRU(size,size,batch_first=True)
        self.backward_scan = nn.GRU(size,size,batch_first=True)
        self.scale = nn.Parameter(torch.tensor([6.,3.]))
        self.score = nn.Sequential(nn.Linear(size*2,size),nn.SiLU(),nn.Linear(size,1,bias=False))

    def forward(self, passage, mask, question, qmask, *, muted=False):
        values = F.layer_norm(self.encode(passage),(self.encode.out_features,))
        fwd = self.forward_scan(values)[0]
        rev = reverse_valid(self.backward_scan(reverse_valid(values,mask))[0],mask)
        token_values = self.score(torch.cat((fwd,rev),-1)).squeeze(-1)
        if muted:
            weights = mask.float()/mask.sum(1,keepdim=True)
        else:
            # Compare every token with every query token. Both a fixed cosine
            # residual and a learned metric are shared across all three events.
            def cosine(x,y):
                return F.normalize(x,dim=-1) @ F.normalize(y,dim=-1).mT
            logits = (self.scale[0]*cosine(passage,question)
                      + self.scale[1]*cosine(self.keys(passage),self.keys(question)))
            valid = mask[:,:,None] & qmask[:,None,:]
            weights = logits.masked_fill(~valid,-torch.inf).flatten(1).softmax(1)
            weights = weights.view_as(logits).sum(-1)
        return (weights*token_values).sum(1)

    def difference(self, bank, valid, refs, *, muted=False):
        q,a,b = refs.unbind(1)
        report = torch.cat((a,b))
        query = q.repeat(2)
        left,right = self(bank[report],valid[report],bank[query],valid[query],muted=muted).chunk(2)
        return left-right


def outcome_loss(difference, action, reward):
    """Each pair is an episode. One rewarded decision writes a temporary scalar.

    Backpropagation in offline training teaches the reader to make this
    single local update useful for predicting a different decision's reward.
    """
    score = difference.view(-1,2)
    action = action.view_as(score)
    reward = reward.view_as(score)
    write = torch.tanh(score[:,0]) * action[:,0] * (2*reward[:,0]-1)
    prediction = write * score[:,1] * action[:,1]
    return F.binary_cross_entropy_with_logits(prediction,reward[:,1])


def draw(refs, sign, generator, batch=64, *, shuffled=False):
    """Simulate two choices under the same random, unobserved reliability rule."""
    device = refs.device
    def bits(size):
        return torch.randint(2,size,generator=generator,device=device).mul(2).sub(1)
    # Each episode uses two different text panels. Candidate presentation and
    # the side tried are randomized independently at both time points.
    panels = torch.randint(len(refs),(batch,1),generator=generator,device=device)
    second = (panels+torch.randint(1,len(refs),(batch,1),generator=generator,device=device))%len(refs)
    index = torch.cat((panels,second),1).flatten()
    cell = torch.randint(8,(batch*2,),generator=generator,device=device)
    rows = refs[index,cell]
    order,action = bits(cell.shape),bits(cell.shape)
    trial = torch.where(order[:,None]>0,rows,rows[:,[0,2,1]])
    reliability = bits((batch,)).repeat_interleave(2)
    reward = (action*order*sign[cell]*reliability>0).float()
    if shuffled:
        reward = reward.roll(1)
    return trial,action.float(),reward


def calibrate_weights(features, activities, scores, budgets=(0,4,8,16,32)):
    """Local matrix updates in the practice stream, without autograd."""
    from .scope_policy import recursive_fit
    streams = len(features)
    result = []
    for n in budgets:
        def chosen(t,choice):
            return scores[torch.arange(streams,device=scores.device),t,choice]
        result.append(recursive_fit(features[:,:n],activities[:,:n],chosen))
    return torch.stack(result,dim=0)
