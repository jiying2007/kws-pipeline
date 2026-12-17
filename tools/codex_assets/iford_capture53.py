"""Collect phase pairs on frozen L5 aligned to Gate52 training views."""
import argparse
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_capture52 import BUILD, waves, inc, torch, features, history, augment, IMAGE
from tools.codex_assets.iford_replay50 import read


def label(k, end, delay, count):
    y = torch.zeros(count,dtype=torch.long)
    if k:
        delta = torch.arange(count)*4800+5040-(end*320+delay)
        y[(delta>=-8400)&(delta<10500)] = -1
        y[(delta>=-640)&(delta<7300)] = k
        if not (y==k).any():
            raise ValueError("lost endpoint")
    return y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--shard",type=int,choices=range(4),required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = waves()
    meta = read(BUILD/"iford-teacher32/targets/teachers.json")
    if [r[-1] for r in rows]!=meta["pcm"]:
        raise ValueError("wrong split")
    table = {r["pcm"]:r for r in meta["alignment"]}
    negatives = [wave for wave,k,_ in rows if not k]
    src = BUILD/f"iford-gate52/part{a.shard}.pt"
    part = torch.load(src,weights_only=True,map_location="cpu")
    if part["image"]!=IMAGE:
        raise ValueError("wrong teacher image")
    w = inc.Window(a.package,inc.LIB)
    _,run = inc.runners(w,True,image=BUILD/"iford-gate44/L5/stream.img",digest=inc.L5_DIGEST)
    if a.dry_run:
        return
    result = []
    for i in range(a.shard,len(rows),4):
        wave,k,key = rows[i]
        rng = np.random.default_rng(52000+i)
        for mode in ([0,1+i%3] if k else [i%4]):
            noise = negatives[rng.integers(len(negatives))]
            delay = int(rng.integers(0,4800))
            x = augment(wave,noise,mode,rng)
            idx,sha,m,teacher,y = part["rows"][len(result)]
            if (idx,sha,m)!=(i,key,mode):
                raise ValueError("view order drift")
            views = []
            # Same waveform, different position relative to the 300 ms cache update.
            for extra in ([0,(1+(i+mode)%7)*640] if k else [0]):
                pcm = np.pad(x,(delay+extra,14400)).tobytes()
                _,q,h = map(np.asarray,zip(*inc.collect(w,run,pcm)))
                data = history(torch.from_numpy(features(q,h))).contiguous()
                target = label(k,table[key]["end"] if k else 0,delay+extra,len(data))
                if not extra and (not torch.equal(y,target) or data.shape!=teacher.shape):
                    raise ValueError("unaligned teacher view")
                views.append((data,target,extra))
            result.append((i,mode,k,views))
        if len(result)%40==0:
            print(len(result),flush=True)
    with (a.root/f"pairs{a.shard}.pt").open("xb") as f:
        torch.save(dict(rows=result,source=inc.sha256(src.read_bytes()).hexdigest(),
                        image=inc.L5_DIGEST),f)
    print("done",len(result))


if __name__=="__main__":
    main()
