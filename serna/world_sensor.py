"""Frozen sensory vocabulary for repeated local world experiments."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .learning_curve import save_new
from .retention_probe import dump, load_models
from .scope_experience import observe_bank


WORDS = {
    "train_state": """garden harbor canal cabin ridge field canyon market meadow studio
        mill library lake pond valley summit orchard cafe school pier fountain castle
        office hallway restaurant patio river schoolhouse theater playground plaza depot
        park tunnel forest station attic tower farm factory schoolyard bakery barn bay
        cave hill town riverbank spring trail garage cottage lodge coast road museum
        court ocean bank beach woodland palace workshop fieldhouse house desert creek bridge""",
    "train_action": """turn spin glide jump step slide travel circle run walk fly tap
        float cross roll rise sail shift move go skip hop bounce push""",
    "guard_state": """roof corner pool hospital crossroads island cliff greenhouse avenue
        harvest porch village ranch courtyard ship cinema store hangar mountain
        landmark hut shop campground hotel path""",
    "guard_action": "drift drive duck shake twist climb dive flip land",
    "test_state": """kitchen observatory lobby gym arena corridor mine beachside
        railway archive hall airport diner dock pasture bayou parkway motel balcony
        chapel crossing lakefront cellar swamp fort lagoon nursery campus classroom arcade
        bunker gallery shelter monument waterfall basement maze platform entrance grange
        pierhead seashore warehouse temple tent""",
    "test_action": """dash jog knock sweep swim sway pedal rotate pass bend drop shuffle
        lift pull kick""",
}
WORDS = {k:v.split() for k,v in WORDS.items()}


def vocabulary():
    texts = [s for group in WORDS.values() for s in group]
    if len(texts)!=len(set(texts)):
        raise ValueError("Sensor vocabulary must be disjoint")
    return texts


def pool(states, mask):
    return (states.float()*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)


def project(values, center, projection):
    return F.normalize((values-center) @ projection, dim=-1)


def encode(model,tok):
    texts = vocabulary()
    bank = observe_bank(model,tok,texts)
    sensor = {}
    for mode in ("native","embedding"):
        full = pool(bank[mode],bank["mask"])
        gen = torch.Generator().manual_seed(7208)
        proj = torch.randn(full.size(-1),48,generator=gen)
        sensor[mode+"_projection"] = proj
        offset = 0
        for name,terms in WORDS.items():
            kind = name.split("_")[-1]
            values = full[offset:offset+len(terms)]
            if name.startswith("train"):
                sensor[mode+"_center_"+kind] = values.mean(0)
            feature = project(values,sensor[mode+"_center_"+kind],proj)
            similarity = feature @ feature.T
            highest = similarity.fill_diagonal_(-1).max().item()
            print(mode,name,len(terms),"highest off-diagonal cosine",round(highest,4),flush=True)
            if not torch.isfinite(feature).all() or highest >= .9999:
                raise ValueError("Indistinguishable observations")
            sensor[mode+"_"+name] = feature
            offset += len(terms)
    return sensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=Path(".serna/serena-regional"))
    for field in ("store","cache","adaptive"):
        p.add_argument("--"+field,type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    args.store.mkdir(parents=True,exist_ok=True)
    model,_,tok = load_models(args)
    sensor = encode(model,tok)
    save_new(args.store,"sensor",sensor)
    dump(args.store/"vocabulary.json",WORDS)


if __name__=="__main__":
    main()
