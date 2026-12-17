"""Isolate L5 feedback errors by replacing one input state at a time."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets import iford_incremental43 as inc


def measure(samples, fp, sim):
    errors = {k:[] for k in ("live","float_states","fix0","fix1","fix2","fix3")}
    states = []
    for x in samples:
        ref = [np.zeros(inc.s02.CACHE,np.float32) for _ in range(4)]
        live = [a.copy() for a in ref]
        for i in range(0,len(x)-9,10):
            v = x[None,None,i:i+10]
            y, *new = fp(v,ref)
            z, *next_live = sim(v,live)
            p = inc.posterior(y[0,0])
            for name in errors:
                if name=="live":
                    out = z
                else:
                    cache = ref if name=="float_states" else [
                        a if j==int(name[-1]) else b for j,(a,b) in enumerate(zip(ref,live))]
                    out = sim(v,cache)[0]
                errors[name].extend(abs(inc.posterior(out[0,0])-p).max(1))
            states.append([np.mean(abs(a-b)) for a,b in zip(new,next_live)])
            ref,live = new,next_live
    if not states:
        raise ValueError("no complete chunks")
    return dict(chunks=len(states),state_mae=np.mean(states,0).tolist(),
                delta={k:dict(mean=float(np.mean(d)),over01=int((np.array(d)>.1).sum()))
                       for k,d in errors.items()})


def training_cache(w, sim, rows, dest):
    chunks, states, outputs = [], [], []
    for _,_,raw,_,_ in rows:
        x = inc.s02.stream.features(w,raw+bytes(16000))
        cache = [np.zeros(inc.s02.CACHE,np.float32) for _ in range(4)]
        for i in range(0,len(x)-9,10):
            chunks.append(x[i:i+10])
            states.append(np.stack(cache)[:,0,0])
            _, *cache = sim(x[None,None,i:i+10],cache)
            outputs.append(np.stack(cache)[:,0,0])
    with dest.open("xb") as f:
        np.savez(f,x=chunks,state=states,next_state=outputs,image=inc.L5_DIGEST,
                 pcm=[inc.sha256(row[2]).hexdigest() for row in rows])
    print("training chunks",len(chunks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--training",action="store_true")
    a = p.parse_args()
    inc.torch.set_num_threads(1)
    w = inc.Window(a.package,inc.LIB)
    img = inc.ROOT/"build/iford-gate44/L5/stream.img"
    fp,sim = inc.runners(w,True,image=img,digest=inc.L5_DIGEST)
    groups,_ = inc.heads.npu_pair.corpus(inc.ROOT/"build/data-publish/kws-data-20260930")
    rows = groups["development_a"]+groups["development_b"]
    samples = [inc.s02.stream.features(w,raw+bytes(23040+(-len(raw))%1280)) for _,_,raw,_,_ in rows]
    if a.dry_run:
        return
    if a.training:
        training_cache(w,sim,groups["train"],a.out/"training.npz")
        return
    report = measure(samples,fp,sim)
    print(report)
    with (a.out/"state.json").open("x") as f:
        json.dump(dict(report,image=inc.L5_DIGEST),f,allow_nan=False)


if __name__=="__main__":
    main()
