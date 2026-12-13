"""Write, reload without episodes, then grade predictions in a third process."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .latent_world import World
from .learning_curve import save_new
from .retention_probe import dump
from .world_exam import hit
from .world_memory import Memory, PlasticWriter, imagine
from .world_queries import queries, truth
from .world_sleep import SEEDS
from .world_walk import BUDGETS, play, scenarios


def predict(weights,states,actions):
    # No writer parameters, live recurrence, previously generated trajectory,
    # rule generator, target index, or write trace is required for reading.
    result = {}
    for name,w in weights.items():
        mem = Memory(w,torch.zeros_like(w))
        for length in (3,4):
            start,path = queries(length,"cpu")
            _,p,_ = imagine(mem,states,states[:,start],actions[:,path])
            result[f"{name}_{length}"] = p.contiguous()
    return result


def digest(data):
    return {k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in data.items()}


def write(root):
    bank = load_file(root/"sensor.safetensors")
    specs,states,actions,starts = scenarios(root,bank,fresh=True)
    weights = {}
    for seed in SEEDS:
        writer = PlasticWriter().eval().requires_grad_(False)
        writer.load_state_dict(load_file(root/f"repeat-{seed}.safetensors"))
        # Re-run the follow-up journeys directly against the simulator.
        _,history = play(writer,[World(*spec) for spec in specs],states,actions,starts,"curious")
        weights[str(seed)] = history[max(BUDGETS)].weights.contiguous()
    save_new(root,"restart-senses",dict(states=states,actions=actions))
    save_new(root,"restart-weights",weights)
    dump(root/"restart-sealed.json",dict(specs=specs,hashes=digest(predict(weights,states,actions))))
    print("Wrote",len(specs),"worlds per seed and",weights[str(SEEDS[0])][0].numel(),"weights per world")


def read(root):
    senses = load_file(root/"restart-senses.safetensors")
    weights = load_file(root/"restart-weights.safetensors")
    output = predict(weights,**senses)
    output.update(predict({"empty":torch.zeros_like(next(iter(weights.values())))},**senses))
    save_new(root,"restart-predictions",output)
    print("Predictions locked")


def grade(root):
    sealed = json.loads((root/"restart-sealed.json").read_text())
    outputs = load_file(root/"restart-predictions.safetensors")
    if digest({k:outputs[k] for k in sealed["hashes"]})!=sealed["hashes"]:
        raise RuntimeError("Predictions changed during restart")
    table = torch.tensor([World(f,s).signature() for f,s in sealed["specs"]])
    results = {}
    for name in [str(x) for x in SEEDS]+["empty"]:
        scores = []
        for length in (3,4):
            start,path = queries(length,"cpu")
            targets,_ = truth(table,torch.ones_like(table,dtype=torch.bool),start,path)
            scores.append(hit(outputs[f"{name}_{length}"],targets).mean())
        results[name] = torch.stack(scores).mean().item()
    print("Identical probability tensors after restart",results)
    dump(root/"restart.json",results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("write","read","grade"))
    p.add_argument("--store",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    with torch.inference_mode():
        {"write":write,"read":read,"grade":grade}[args.stage](args.store)
