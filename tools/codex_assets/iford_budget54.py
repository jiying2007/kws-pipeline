"""Match primary-only event budgets on speech/background, then freeze for other suites."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_primary46 import r,candidates,replay


def independent_pairs(old,new):
    # Same backbone. Keep the old normalization for repeat and give it tie priority.
    pairs = [p for p in old if p[1]==2]+[p for p in new if p[1]==1]
    return sorted(pairs,key=lambda p:p[0])


def fit(streams,limits):
    # Independent caps per keyword and source. Re-evaluate shared refractory effects.
    def counts(rows,cut):
        events = replay(rows,cut)
        return [sum(k==word for _,k in events) for word in (1,2)]
    best = None
    for a in range(50,101):
        for b in range(70,101):
            rank = (a+b,max(a-50,b-70),a)
            if best is not None and rank>=best[0]:
                continue
            if all(all(v<=cap for v,cap in zip(counts(rows,(a,b)),bounds))
                   for rows,bounds in zip(streams,limits)):
                best = rank,(a,b)
    return best[1] if best else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--key",required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--independent",action="store_true")
    p.add_argument("--packed",action="store_true")
    args = p.parse_args()
    if args.packed and not args.independent:
        p.error("packed requires independent scoring")
    if args.independent and args.key!="partial0":
        p.error("independent comparison requires identical backbone")
    r.torch.set_num_threads(1)
    if args.key not in ("room1212","room2346","room3407","all125","all250","all500","partial0","partial125"):
        p.error("invalid candidate")
    path = args.root/args.key
    graph = path/"step.onnx" if path.is_dir() else path.with_suffix(".onnx")
    nets = [r.old.npu_ptq.session(f.read_bytes()) for f in (r.GRAPH.with_name("word31.onnx"),graph)]
    if args.packed:
        packed = r.old.npu_ptq.session((args.root/"split.onnx").read_bytes())
        from tools.codex_assets.iford_heads41 import features,torch
        def packed_pairs(raw):
            x = features(torch.frombuffer(bytearray(bytes(160)+raw+bytes(-len(raw)%1280)),
                                          dtype=torch.int16).float()/32768).numpy()
            state = np.zeros(packed.get_inputs()[1].shape,np.float32)
            frames = []
            for i in range(0,len(x),2):
                z,state = packed.run(None,dict(features=x[i:i+2].T[None,:,None,:],history=state))
                frames.append(z[0,:,0].T)
            logits = torch.from_numpy(np.concatenate(frames))
            return tuple(candidates(logits[:,ids].softmax(1).numpy()) for ids in ([0,1,2],[0,9,2]))
    if args.dry_run:
        return
    data = {}
    for suite in ("speech","playback","repeat","mixed","transfer"):
        if suite in ("speech","transfer"):
            with ProcessPoolExecutor(1,mp_context=get_context("spawn")) as worker:
                batch = worker.submit(r.old.load_suite,suite).result(timeout=120)
        else:
            batch = r.old.inputs(suite)
        for name,raw,spans,names in batch:
            with np.load(r.ROOT/f"build/iford-gate45/{name}.npz") as ref:
                if sha256(raw).hexdigest()!=str(ref["pcm"]):
                    raise ValueError("PCM drift")
            pairs = packed_pairs(raw) if args.packed else [candidates(r.old.primary(net,raw)[0]) for net in nets]
            data[name] = (spans,names,*pairs)
    calibration = ("speech","background")
    if args.independent:
        data = {n:(s,names,old,independent_pairs(old,new)) for n,(s,names,old,new) in data.items()}
    limits,streams = [],[]
    for name in calibration:
        spans,_,old,new = data[name]
        if any(s[2] for s in spans):
            raise ValueError("calibration must be negative")
        events = replay(old,(50,70))
        limits.append([sum(k==word for _,k in events) for word in (1,2)])
        streams.append(new)
    cut = fit(streams,limits)
    if cut is None:
        raise ValueError("budget infeasible")
    rows = {}
    for name,(spans,names,old,new) in data.items():
        def score(pairs,threshold):
            events = replay(pairs,threshold)
            trials = r.old.bench.r.split(dict(events=[k for _,k in events],
                hit_blocks=[b for b,_ in events],confirm_blocks=[]),spans)
            hits = {i for i,row in enumerate(trials) if row["label"] and row["events"]==[row["label"]]}
            return r.metrics(events,spans,names),hits
        base,good = score(old,(50,70))
        candidate,hits = score(new,cut)
        rows[name] = dict(base=base,candidate=candidate,lost=len(good-hits),gained=len(hits-good))
    test = [v for n,v in rows.items() if n not in calibration]
    delta = [sum(v["candidate"][i]-v["base"][i] for v in test) for i in range(6)]
    print(args.key,cut,delta,sum(v["lost"] for v in test),flush=True)
    prefix = "independent-" if args.independent else "budget-"
    if args.packed:
        prefix = "packed-"
    with (args.root/(prefix+args.key+".json")).open("x") as f:
        json.dump(dict(cut=cut,limits=limits,rows=rows,delta=delta),f)


if __name__=="__main__":
    main()
