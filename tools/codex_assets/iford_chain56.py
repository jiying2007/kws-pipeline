"""Replay actual S02 inputs through the C scheduling/decision code at fixed presets."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from tools.codex_assets.iford_s02_56 import BUILD,IMAGES,NAMES,fetch,r,features,split_pairs,candidates,replay
from tools.codex_assets.iford_fusion43 import sequence_scores
from tools.codex_assets.iford_replay50 import REF,read,inc
from tools.codex_assets.iford_eval41 import predict,secondary,verifier


def load_logits(root,key,name,pcm,feature_hash,n):
    with np.load(root/f"{key}-{name}.npz") as src:
        z = src["z"]
        _,digest,width = IMAGES[key]
        if (str(src["image"])!=digest or str(src["pcm"])!=pcm or str(src["features"])!=feature_hash or
                z.shape!=(n*2,width) or z.dtype!=np.float32 or not np.isfinite(z).all()):
            raise ValueError("logit provenance mismatch")
        return np.ascontiguousarray(z)


def events_report(events,spans,names):
    grouped = r.old.bench.r.split(dict(events=[w for _,w in events],
        hit_blocks=[b for b,_ in events],confirm_blocks=[]),spans)
    good = [i for i,t in enumerate(grouped) if t["label"]>0 and t["events"]==[t["label"]]]
    bad = [i for i,t in enumerate(grouped) if t["label"]<=0 and t["events"]]
    metrics = r.metrics(events,spans,names)
    if sum(metrics[:2])!=len(good):
        raise ValueError("trial count mismatch")
    return dict(metrics=metrics,good=good,bad=bad,events=events)


def primary(z,spans,names):
    scores = torch.from_numpy(z)
    pairs = candidates(scores[:,:3].softmax(1).numpy()) if z.shape[1]==9 else split_pairs(scores)
    return events_report(replay(pairs,(50,70)),spans,names)


def trial_activity(out,spans):
    """Masks describe scheduled windows. They do not identify speech boundaries."""
    if spans[0][0]!=0 or spans[-1][1]!=len(out) or any(
            a[1]!=b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError("trial coverage mismatch")
    rows = []
    for lo,hi,label,_ in spans:
        if hi<=lo or label not in (-1,0,1,2):
            raise ValueError("invalid span")
        part = out[lo:hi]
        rows.append(dict(requests=int(np.count_nonzero(part[:,1])),
                         targeted=int(np.count_nonzero(part[:,1]==label)) if label>0 else 0,
                         scans=int(np.count_nonzero(part[:,1]==3)),
                         checked=int(part[:,2].sum()),extra=int(part[:,4].sum())))
    return rows


CHECK = ct.CFUNCTYPE(ct.c_int,ct.c_int,ct.POINTER(ct.c_float))
INT = np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
FLOAT = np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")


def run_chain(lib,z,levels,t,q,h,check):
    n,cols = len(levels),z.shape[1]
    if (z.shape!=(2*n,cols) or cols not in (9,11) or levels.shape!=(n,) or
            t.ndim!=1 or not len(t) or np.any(np.diff(t)<=0) or t[0]<0 or t[-1]>=n or
            q.shape!=(len(t),10,5) or h.shape!=(len(t),512) or
            not all(np.isfinite(x).all() for x in (z,q,h))):
        raise ValueError("invalid stream")
    trace = ct.CDLL(str(lib.resolve())).trace56
    trace.argtypes = [ct.c_int,ct.c_int,FLOAT,INT,ct.c_int,INT,FLOAT,FLOAT,FLOAT,CHECK,INT]
    trace.restype = ct.c_int
    errors = []

    @CHECK
    def window(b,dst):
        try:
            v = np.asarray(check(b),dtype=np.float32)
            if v.shape!=(2,2) or not np.isfinite(v).all() or (v<0).any() or (v>1).any():
                raise ValueError("invalid verifier result")
            np.ctypeslib.as_array(dst,shape=(4,))[:] = v.ravel()
            return 0
        except Exception as err:
            errors.append(err)
            return -1

    out = np.zeros((n,6),np.int32)
    rc = trace(n,cols,z,levels,len(t),t,q,h,sequence_scores(q).astype(np.float32),window,out)
    if errors:
        raise errors[0]
    if rc!=0 and not (rc==1 and t[-1]==n-1 and out[-1,5]):
        raise ValueError(f"incomplete replay {rc}")
    return out


def evaluate(root,raw,name,spans,names,models,verify,secondary_head,extra):
    pcm = sha256(raw).hexdigest()
    with np.load(REF/f"{name}-0.npz") as d:
        info = json.loads(str(d["info"]))
        t,q,h = [np.ascontiguousarray(d[k],dtype=dt) for k,dt in
                 (("t",np.int32),("q",np.float32),("h",np.float32))]
    if (pcm!=info["pcm"] or info["engine"]!=inc.L5_DIGEST or
            info["spans"]!=json.loads(json.dumps(spans)) or info["names"]!=list(names)):
        raise ValueError("secondary or label drift")
    levels = np.abs(np.frombuffer(raw,"<i2").astype(np.int32).reshape(-1,640)).mean(1).astype(np.int32)
    x = features(torch.frombuffer(bytearray(bytes(160)+raw),dtype=torch.int16).float()/32768).numpy()
    digest = sha256(x.tobytes()).hexdigest()
    cache = info["scores"]
    for suffix in (("","-trained") if extra=="-calibrated" else ("",)):
        cache_file = root/f"checks-{name}{suffix}.json"
        if not cache_file.exists():
            continue
        more = read(cache_file)
        if more["pcm"]!=pcm:
            raise ValueError("invalid verifier cache")
        cache.update(more["scores"])
    new = {}

    def check(b):
        if str(b) not in cache:
            stop = (b+1)*1280
            logits,ids,v = verify(raw[max(0,stop-77280):stop],0)
            hard = [float(v[-20:][ids[-20:]==k].max(initial=0)) for k in (1,2)]
            learned = predict(secondary_head,secondary(logits)).tolist()
            cache[str(b)] = new[str(b)] = (hard,learned)
        return cache[str(b)]

    result = {}
    inputs = {k:load_logits(root,k,name,pcm,digest,len(levels)) for k in IMAGES}
    for model in models:
        key = "old" if model in ("old","old_scan","old_cal") else "dual"
        z = inputs[key]
        if model in ("old","dual"):
            result[key+"-primary"] = primary(z,spans,names)
        out = run_chain(root/(model+".so"),z,levels,t,q,h,check)
        events = [[int(b),int(out[b,0])] for b in np.flatnonzero(out[:,0])]
        result[model] = events_report(events,spans,names)
        if extra:
            result[model]["activity"] = trial_activity(out,spans)
        result[model].update(checks=int(out[:,2].sum()),deferred=int(out[:,5].sum()),
                             requests=int(np.count_nonzero(out[:,1])),extra=int(out[:,4].sum()))
    if new:
        dest = root/f"checks-{name}{extra}.json"
        with dest.open("x") as f:
            json.dump(dict(pcm=pcm,scores=new),f,allow_nan=False)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--suite",choices=("repeat","playback","mixed","speech","transfer"),required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--trained",action="store_true")
    mode.add_argument("--calibrated",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    verify = verifier(args.package,"s02",detailed=True)
    heads = BUILD/"iford-heads41/heads.json"
    if sha256(heads.read_bytes()).hexdigest()!=read(r.BASE/f"s02{args.suite}.json")["heads"]:
        raise ValueError("secondary model drift")
    secondary_head = read(heads)["secondary"]
    models = ["old","dual","restore"]
    extra = ""
    if args.trained:
        models += ["control","feedback","teacher","control55","feedback55","teacher55",
                   "old_scan","dual_scan"]
        extra = "-trained"
    if args.calibrated:
        models = ["old_cal","dual_cal","teacher_cal"]
        extra = "-calibrated"
    for name,raw,spans,names in fetch(args.suite):
        if name not in NAMES:
            raise ValueError("unexpected suite")
        if args.dry_run:
            continue
        result = evaluate(args.root,raw,name,spans,names,models,verify,secondary_head,extra)
        print(name,[(k,v["metrics"][:4],v.get("checks")) for k,v in result.items()],flush=True)
        with (args.root/f"chain-{name}{extra}.json").open("x") as f:
            json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
