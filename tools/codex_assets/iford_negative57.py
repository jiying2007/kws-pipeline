"""Whole held-out HI-MIA-CW development stress test, primary pairs only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_chain56 import BUILD,features,r,read
from tools.codex_assets.iford_eval55 import run,candidates,replay
from tools.codex_assets.pcr02_r1_stress import load,verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--phase",choices=["float","qdq"],required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    source = BUILD/"himia-hardneg-20260928"
    split = source/"speaker-split.json"
    verify(split,"d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1")
    partition = read(split)
    groups,pcm = load(source)
    if (set(groups)!=set(partition["holdout_speakers"]) or
        set(groups)&set(partition["train_speakers"]) or len(pcm)!=7006):
        raise ValueError("incorrect speaker split")
    if args.dry_run:
        return
    file = "word31.onnx" if args.phase=="float" else "word31.qdq.onnx"
    paths = {"old":r.GRAPH.with_name(file)}
    for mode in ("joint","margin"):
        for seed in (1212,2346):
            key = mode+str(seed)
            paths[key] = args.root/key/file
    sessions = {k:r.old.npu_ptq.session(f.read_bytes()) for k,f in paths.items()}
    result = []
    for index,keys in enumerate(groups.values()):
        raw = b"".join(pcm[k] for k in keys)
        row = dict(pcm=sha256(raw).hexdigest(),samples=len(raw)//2,clips=len(keys),counts={})
        x = features(torch.frombuffer(bytearray(bytes(160)+raw+bytes(-len(raw)%1280)),dtype=torch.int16).float()/32768)
        for key,net in sessions.items():
            z = run(net,x.numpy())
            events = replay(candidates(z[:,:3].softmax(1).numpy()),(50,70))
            row["counts"][key] = [sum(w==i for _,w in events) for i in (1,2)]
        print(index,row["counts"],flush=True)
        result.append(row)
    with (args.root/f"negative-{args.phase}.json").open("x") as f:
        json.dump(dict(streams=result,models={k:sha256(f.read_bytes()).hexdigest() for k,f in paths.items()}),f)


if __name__=="__main__":
    main()
