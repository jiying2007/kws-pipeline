"""Replay 56 and 57 support heads with the same S02 window cache."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_chain56 import (BUILD,REF,read,inc,fetch,load_logits,features,
    run_chain,events_report,verifier,secondary,predict,primary)
from tools.codex_assets.iford_mine56 import heads
from tools.codex_assets.iford_s02_56 import IMAGES
from tools.codex_assets.iford_report56 import compare
from tools.codex_assets.iford_reserve57 import reserve
from tools.codex_assets.iford_capture57 import merge,IMAGE

BASE = BUILD/"iford-gate56"


def trace(path,raw,spans,names):
    with np.load(path) as d:
        meta = json.loads(str(d["info"]))
        if (meta["pcm"]!=sha256(raw).hexdigest() or meta["spans"]!=[list(s) for s in spans]
                or meta["names"]!=list(names) or meta.get("image",meta.get("engine"))!=inc.L5_DIGEST):
            raise ValueError("secondary inputs changed")
        return [np.ascontiguousarray(d[k],dtype=dt) for k,dt in
                (("t",np.int32),("q",np.float32),("h",np.float32))],meta.get("scores",{})


def evaluate(root,name,raw,spans,names,verify,model,*,candidate=False):
    pcm = sha256(raw).hexdigest()
    levels = np.abs(np.frombuffer(raw,"<i2").astype(np.int32).reshape(-1,640)).mean(1).astype(np.int32)
    inputs = {}
    if name=="reserve":
        args,cache = trace(root/"reserve-stream.npz",raw,spans,names)
        for key,image in (("old",IMAGES["old"][1]),("candidate",sha256((root/"word35.img").read_bytes()).hexdigest())):
            with np.load(root/f"reserve-{key}.npz") as src:
                meta = json.loads(str(src["info"]))
                if meta["pcm"]!=pcm or meta["image"]!=image:
                    raise ValueError("primary source drift")
                inputs[key] = src["z"]
    else:
        args,cache = trace(REF/f"{name}-0.npz",raw,spans,names)
        for suffix in ("","-trained","-calibrated"):
            f = BASE/f"checks-{name}{suffix}.json"
            if f.exists():
                v = read(f)
                if v["pcm"]!=pcm:
                    raise ValueError("cache drift")
                cache.update(v["scores"])
        x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768)
        inputs["old"] = load_logits(BASE,"old",name,pcm,sha256(x.numpy().tobytes()).hexdigest(),len(levels))
        if candidate:
            chunks = []
            for i in range(4):
                with np.load(root/f"{name}-{i}.npz") as src:
                    if (str(src["pcm"])!=pcm or str(src["image"])!=IMAGE or
                            str(src["features"])!=sha256(x.numpy().tobytes()).hexdigest()):
                        raise ValueError("S02 part inputs changed")
                    chunks.append(src["z"])
            inputs["candidate"] = merge(chunks,len(levels))

    def check(b):
        if str(b) not in cache:
            stop = (b+1)*1280
            logits,ids,v = verify(raw[max(0,stop-77280):stop],0)
            hard = [float(v[-20:][ids[-20:]==k].max(initial=0)) for k in (1,2)]
            cache[str(b)] = [hard,predict(model,secondary(logits)).tolist()]
        return cache[str(b)]

    results = {}
    for key,z in inputs.items():
        results[key+"_primary"] = primary(z,spans,names)
        for head,lib in (("56",BASE/"old_cal.so"),("57",root/"support.so")):
            out = run_chain(lib,z,levels,*args,check)
            events = [[int(b),int(out[b,0])] for b in np.flatnonzero(out[:,0])]
            row = events_report(events,spans,names)
            row["checks"] = int(out[:,2].sum())
            if name!="reserve" and head=="56" and key=="old":
                prev = read(BASE/f"chain-{name}-calibrated.json")["old_cal"]
                if any(row[k]!=prev[k] for k in row):
                    raise ValueError("reference not reproduced")
            results[key+head] = row
            row["change"] = compare(results["old56"],row,spans)
    print(name,{k:v["metrics"][:4] for k,v in results.items()},flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--suite",choices=("development","reserve","full"),required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    verify = verifier(a.package,"s02",detailed=True)
    model = heads()["secondary"]
    if a.dry_run:
        return
    out = {}
    if a.suite=="reserve":
        out["reserve"] = evaluate(a.root,"reserve",*reserve(),verify,model)
    else:
        for suite in ("repeat","playback","speech","mixed","transfer"):
            for args in fetch(suite):
                out[args[0]] = evaluate(a.root,*args,verify,model,candidate=a.suite=="full")
    with (a.root/f"{a.suite}.json").open("x") as f:
        json.dump(out,f,allow_nan=False)


if __name__=="__main__":
    main()
