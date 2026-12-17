"""Training-only continuous S02 feedback, with pinned Chinese teacher alignment."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_s02_56 import BUILD, IMAGES, simulator, infer, features
from tools.codex_assets.iford_align49 import waves
from tools.codex_assets.iford_teacher import ENCODER, fun


def training():
    p = BUILD/"iford-teacher32/targets"
    meta = json.loads((p/"teachers.json").read_text())
    rows = waves()
    if (meta["encoder"]!=ENCODER or meta["files"]!=fun.PINS or
            meta["pcm"]!=[key for _,_,key in rows] or
            sha256((p/"teachers.pt").read_bytes()).hexdigest()!=meta["digest"]):
        raise ValueError("wrong training input")
    return rows,meta


def timeline(rows,meta,part):
    labels = {r["pcm"]:r for r in meta["alignment"]}
    indices = np.random.default_rng(56).permutation(len(rows))[part::2]
    samples,spans = [],[]
    start = 0
    for idx in indices:
        x,k,key = rows[idx]
        if k and labels[key]["label"]!=k:
            raise ValueError("training word mismatch")
        x = x.astype("<i2")
        if sha256(x.tobytes()).hexdigest()!=key:
            raise ValueError("invalid training samples")
        # Append silence up to the next 40 ms boundary and allow word tail emission.
        samples.append(np.pad(x,(0,(-len(x))%640+8*640)))
        end = start+len(samples[-1])//320
        spans.append((start,end,k,key))
        start = end
    return np.concatenate(samples).tobytes(),spans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--part",type=int,choices=(0,1),required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    rows,meta = training()
    raw,spans = timeline(rows,meta,args.part)
    net = simulator("dual")
    x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768).numpy()
    if len(x)!=spans[-1][1]:
        raise ValueError("misaligned feature length")
    print("training",args.part,len(spans),len(x)//2,flush=True)
    if args.dry_run:
        return
    z = infer(net,x,11)
    with (args.root/f"training-{args.part}.npz").open("xb") as f:
        np.savez(f,z=z,spans=json.dumps(spans),pcm=sha256(raw).hexdigest(),
                 image=IMAGES["dual"][1],teacher=meta["digest"])


if __name__=="__main__":
    main()
