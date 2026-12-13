"""A continuous circuit, process-control and logistics curriculum.

All names and hidden roles stay on the simulator side. Positive effects toggle
an output. Fresh cases and probes occupy separate halves of the state space.
"""
from dataclasses import dataclass
import torch
from .circuit_panels import unpack

# Source application, analogous application, transferable relationship.
PAIRS = (("electrical cutover","reservoir inlet selection","select"),
         ("voting threshold","temperature sensor consensus","quorum"),
         ("direction relay","conveyor reversing clutch","invert"))
# Every challenge uses all four inputs for the first time in this curriculum.
NEW = ("parity_check","qualified_vote","conditional_routing",
       "majority_reversal","exception_override","switched_parity")
ORDER = (0,1,5,2,4,3)  # even-length balanced Latin square, including carry-over
SEEDS = (219851,219859,219871,219877,219881,219889)
LANES = 12


@dataclass(frozen=True)
class World:
    stage: str
    laws: tuple
    x: torch.Tensor
    y: torch.Tensor
    q: torch.Tensor
    truth: torch.Tensor
    active: torch.Tensor
    roles: torch.Tensor


def law(kind,values):
    a,b,c,d = values.unbind(-1)
    if kind=="select":
        return torch.where(c>0,a,b)
    if kind=="quorum":
        return (a+b+c).sign()
    if kind=="invert":
        return torch.where(c>0,a*b,a)
    if kind=="parity_check":
        return a*b*c*d
    if kind=="qualified_vote":
        return (a+b+c*d).sign()
    if kind=="conditional_routing":
        return torch.where(c>0,a*b,d)
    if kind=="majority_reversal":
        return a*(b+c+d).sign()
    if kind=="exception_override":
        return torch.where((b>0)&(c>0)&(d>0),-a,a)
    if kind=="switched_parity":
        return a*torch.where(c>0,b,d)
    raise ValueError(kind)


def _side(stage,index,z):
    """Other outputs change their rules between applications."""
    a,b,c,d,e = z.unbind(1)
    if stage=="challenge":
        return a*b, torch.where(c>0,d,e)
    if stage=="source":
        return ((a,b*c),(a*b,c),(torch.minimum(a,b),c*d))[index]
    return ((a*b,torch.maximum(c,d)),(torch.maximum(a,b),c*d),(a,b*c))[index]


def _draw(pool,unused,roles,count,rng):
    # Stratify on public input combinations only. Draw once per world,
    # without replacement over a lane's entire stream. Never sort by outcome.
    cols = pool[:,roles[:4]]
    code = ((cols>0).long()*torch.tensor([1,2,4,8])).sum(-1)
    ranks = torch.rand(len(pool),generator=rng)
    by_input = (code[:,None]==torch.arange(16)) & unused[:,None]
    if (by_input.sum(0)<count).any():
        raise ValueError("Too few fresh cases")
    rows = ranks[:,None].masked_fill(~by_input,-1).topk(count,dim=0).indices.flatten()
    unused[rows] = False
    return pool[rows[torch.randperm(len(rows),generator=rng)]]


def curriculum(index,*,different=False,lanes=LANES):
    """One coherent sequence. Treatments differ in source outcomes alone."""
    if lanes<3 or lanes%3:
        raise ValueError("Use complete triples of devices")
    rng = torch.Generator().manual_seed(SEEDS[index])
    ids = torch.randperm(4096,generator=torch.Generator().manual_seed(325979))
    visible,probes = unpack(ids).chunk(2)
    unused = torch.ones(2,lanes,len(visible),dtype=torch.bool)
    sequence = []
    for block,offset in enumerate(ORDER):
        # One target inlet moves to a former side-rule channel. The output
        # and other two relevant readings keep the same functional roles.
        original = torch.rand(lanes,12,generator=rng).argsort(1)
        moved = original[:,[4,1,2,0,5,6,7,8,3,9,11,10]]
        other = torch.rand(lanes,12,generator=rng).argsort(1)
        signs = 2*torch.randint(2,(lanes,9),generator=rng).float()-1
        new_signs = 2*torch.randint(2,(lanes,9),generator=rng).float()-1
        for stage,wiring in (("source",original),("analog",moved),("challenge",other)):
            rows,labels = [],[]
            for row,slots in enumerate(wiring):
                domain = (block+row+index)%len(PAIRS)
                alt = int(different and stage=="source")*(1+index%2)
                kind = (NEW[(index+offset)%len(NEW)] if stage=="challenge"
                        else PAIRS[(domain+alt)%len(PAIRS)][2])
                x = _draw(visible,unused[0,row],slots,1,rng)
                q = _draw(probes,unused[1,row],slots,2,rng)
                states = torch.cat([x,q])
                sign = new_signs[row] if stage=="challenge" else signs[row]
                z = states[:,slots[:9]]*sign
                changes = -torch.ones_like(states)
                changes[:,slots[9:]] = torch.stack((law(kind,z[:,:4]),*_side(stage,domain,z[:,4:])),1)
                rows.append((x,-x*changes[:16],q,changes[16:]))
                labels.append(kind)
            sequence.append(World(stage,tuple(labels),*(torch.stack(t) for t in zip(*rows,strict=True)),
                                  wiring[:,9:],wiring))
    return sequence
