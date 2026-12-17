"""Interpolate aligned primary weights offline, retaining the single streaming graph."""
import argparse
from pathlib import Path
import torch
from tools.codex_assets.iford_factorial import backbone
from tools.codex_assets.iford_word_ipu import lower
from tools.codex_assets.iford_probe54 import BUILD,read,r


def blend(parent, models, fraction, greeting_only):
    if not models or not 0<=fraction<=1 or any(m.keys()!=parent.keys() for m in models):
        raise ValueError("incompatible states")
    out = {}
    for name,weight in parent.items():
        target = torch.stack([m[name] for m in models]).mean(0)
        if target.shape!=weight.shape or not torch.isfinite(target).all():
            raise ValueError("invalid weights")
        value = torch.lerp(weight,target,fraction)
        if greeting_only and name.startswith(("words.","phones.")):
            value = weight.clone()
            if name.startswith("words."):
                value[1] = target[1]
        out[name] = value
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    net = backbone(torch,"mixed",64).eval()
    def load(path):
        weights = torch.load(path/"word.pt",weights_only=True,map_location="cpu")
        net.load_state_dict(weights)
        return weights
    parent = load(BUILD/"iford-cascade35/stream1212")
    if lower(torch,net)!=r.GRAPH.with_name("word31.onnx").read_bytes():
        raise ValueError("baseline graph drift")
    models = []
    for seed in (1212,2346,3407):
        src = args.root/f"room{seed}"
        info = read(src/"train.json")
        models.append(load(src))
        if (info["seed"]!=seed or not info["room"] or info["qat"]!=60 or
                lower(torch,net)!=(src/"step.onnx").read_bytes()):
            raise ValueError("wrong source model")
    for frac,partial in ((.125,False),(.25,False),(.5,False),(0.,True),(.125,True)):
        name = ("partial" if partial else "all")+str(int(frac*1000))
        weights = blend(parent,models,frac,partial)
        net.load_state_dict(weights)
        graph = lower(torch,net)
        if not args.dry_run:
            with (args.root/(name+".onnx")).open("xb") as f:
                f.write(graph)


if __name__=="__main__":
    main()
