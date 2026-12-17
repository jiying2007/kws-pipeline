"""Collect pinned S02 training views without using evaluation inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_align49 import waves
from tools.codex_assets.iford_temporal45 import inc, features, history, torch

IMAGE = "e1f257190e718b00e377f0a55faf5fc5a40204cb38d568f9486ed97811fb9b10"
BUILD = inc.ROOT/"build"


def augment(wave, noise, mode, rng):
    x = wave.astype(np.float64)
    if mode == 1:
        bg = np.resize(noise.astype(np.float64),len(x))
        x += bg*(np.linalg.norm(x)/max(1.,np.linalg.norm(bg)))*10**(-rng.uniform(4,14)/20)
    elif mode == 2:
        x *= rng.uniform(1.1,1.8)*32768/max(1.,abs(x).max())
    elif mode == 3:
        x *= rng.uniform(.025,.15)
        x[480:] += .24*x[:-480]
        x += rng.normal(0,32,len(x))
    elif mode:
        raise ValueError("unknown condition")
    return np.rint(x).clip(-32768,32767).astype("<i2")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",required=True,type=Path)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--shard",required=True,type=int,choices=range(4))
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = waves()
    info = json.loads((BUILD/"iford-teacher32/targets/teachers.json").read_text())
    if [r[-1] for r in rows]!=info["pcm"]:
        raise ValueError("wrong split")
    table = {r["pcm"]:r for r in info["alignment"]}
    negatives = [wave for wave,k,_ in rows if not k]
    w = inc.Window(a.package,inc.LIB)
    _,run = inc.runners(w,True,image=BUILD/"iford-gate51/stream.img",digest=IMAGE)
    if a.dry_run:
        return
    result = []
    for i in range(a.shard,len(rows),4):
        wave,k,key = rows[i]
        rng = np.random.default_rng(52000+i)
        if k and table[key]["label"]!=k:
            raise ValueError("teacher mismatch")
        modes = [0,1+i%3] if k else [i%4]
        for mode in modes:
            noise = negatives[rng.integers(len(negatives))]
            delay = int(rng.integers(0,4800))
            x = augment(wave,noise,mode,rng)
            pcm = np.pad(x,(delay,14400)).tobytes()
            _,q,h = map(np.asarray,zip(*inc.collect(w,run,pcm)))
            data = history(torch.from_numpy(features(q,h))).contiguous()
            y = torch.zeros(len(data),dtype=torch.long)
            if k:
                delta = torch.arange(len(data))*4800+5040-(table[key]["end"]*320+delay)
                y[(delta>=-8400)&(delta<10500)] = -1
                y[(delta>=-640)&(delta<7300)] = k
                if not (y==k).any():
                    raise ValueError("missing target")
            result.append((i,key,mode,data,y))
        if len(result)%30==0:
            print("views",len(result),flush=True)
    with (a.root/f"part{a.shard}.pt").open("xb") as f:
        torch.save(dict(image=IMAGE,rows=result),f)
    print("done",len(result),sum(len(row[-1]) for row in result))


if __name__=="__main__":
    main()
