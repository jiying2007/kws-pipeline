"""Compare independent heads on the same frozen streams and keyword event caps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_budget54 import candidates,fit,independent_pairs,r,replay
from tools.codex_assets.iford_heads41 import features
from tools.codex_assets.iford_train55 import independent


def split_pairs(z):
    if z.ndim!=2 or z.shape[1]!=11 or not torch.isfinite(z).all():
        raise ValueError("invalid independent logits")
    return independent_pairs(*(candidates(independent(z,k).softmax(1).numpy()) for k in (2,1)))


def run(net,x):
    state = np.zeros(net.get_inputs()[1].shape,np.float32)
    frames = []
    for i in range(0,len(x),2):
        y,state = net.run(None,dict(features=x[i:i+2].T[None,:,None,:],history=state))
        frames.append(y[0,:,0].T)
    return torch.from_numpy(np.concatenate(frames))


def offline(model,x):
    state = np.zeros((1,1,126,64),np.float32)
    frames = []
    for i in range(0,len(x),2):
        model.set_input(0,x[i:i+2][None,None].copy())
        model.set_input(1,state)
        model.invoke()
        frames.append(model.get_output(0)[0,0].copy())
        state = model.get_output(1).copy()
    return torch.from_numpy(np.concatenate(frames))


def summarize(data):
    limits,streams = [],[]
    calibration = ("speech","background")
    for name in calibration:
        spans,_,old,new = data[name]
        if any(s[2] for s in spans):
            raise ValueError("positive calibration")
        events = replay(old,(50,70))
        limits.append([sum(k==word for _,k in events) for word in (1,2)])
        streams.append(new)
    cut = fit(streams,limits)
    if cut is None:
        raise ValueError("infeasible budget")
    rows = {}
    for name,(spans,names,old,new) in data.items():
        def score(pairs,threshold):
            events = replay(pairs,threshold)
            trials = r.old.bench.r.split(dict(events=[k for _,k in events],
                hit_blocks=[b for b,_ in events],confirm_blocks=[]),spans)
            good = {i for i,t in enumerate(trials) if t["label"] and t["events"]==[t["label"]]}
            bad = {i for i,t in enumerate(trials) if not t["label"] and t["events"]}
            return r.metrics(events,spans,names),good,bad
        base,good,prior = score(old,(50,70))
        candidate,hits,bad = score(new,cut)
        rows[name] = dict(base=base,candidate=candidate,lost=sorted(good-hits),
                          gained=sorted(hits-good),new_false=sorted(bad-prior))
    test = [v for n,v in rows.items() if n not in calibration]
    delta = [sum(v["candidate"][i]-v["base"][i] for v in test) for i in range(6)]
    return dict(cut=cut,limits=limits,rows=rows,delta=delta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--phase",choices=("float","qdq","offline"),required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--ablate",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    phase = args.phase
    if args.ablate and phase=="offline":
        p.error("ablation requires host graphs")
    path = args.root/{"float":"word31.onnx","qdq":"word31.qdq.onnx","offline":"word35.img"}[phase]
    parent = r.GRAPH.with_name("word31.onnx") if phase=="float" else r.GRAPH
    if phase=="offline":
        import calibrator_custom as sdk
        sdk.set_soc_version("iford")
        parent = r.GRAPH.with_name("word35.img")
        base,net = [sdk.offline_simulator(str(f),input_config=str(r.ROOT/"configs/research/iford-word.ini"),
                                         show_log=False) for f in (parent,path)]
    else:
        base = r.old.npu_ptq.session(parent.read_bytes())
        net = r.old.npu_ptq.session(path.read_bytes())
    if args.dry_run:
        return
    data = {}
    ablations = {}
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
            x = features(torch.frombuffer(bytearray(bytes(160)+raw+bytes(-len(raw)%1280)),
                                          dtype=torch.int16).float()/32768).numpy()
            infer = offline if phase=="offline" else run
            old = candidates(infer(base,x)[:,:3].softmax(1).numpy())
            z = infer(net,x)
            if z.shape[1]==9 and not args.ablate:
                new = candidates(z[:,:3].softmax(1).numpy())
            else:
                new = split_pairs(z)
            data[name] = (spans,names,old,new)
            if args.ablate:
                for a,b in ((0,0),(1,0),(0,1),(.25,0),(0,.25),(.25,.25),(.5,.5)):
                    variant = z.clone()
                    variant[:,9] = torch.lerp(z[:,1],z[:,9],float(a))
                    variant[:,10] = torch.lerp(z[:,2],z[:,10],float(b))
                    ablations.setdefault(f"{a}-{b}",{})[name] = (spans,names,old,split_pairs(variant))
            print(name,len(z),flush=True)
    result = summarize(data)
    result.update(model=sha256(path.read_bytes()).hexdigest(),baseline=sha256(parent.read_bytes()).hexdigest())
    print(result["cut"],result["delta"],sum(len(v["lost"]) for v in result["rows"].values()))
    prefix = "ablation" if args.ablate else "events"
    if args.ablate:
        result["variants"] = {key:summarize(rows) for key,rows in ablations.items()}
    with (args.root/f"{prefix}-{phase}.json").open("x") as f:
        json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
