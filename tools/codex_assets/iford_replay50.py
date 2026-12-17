"""Evaluate paired heads and cross-chunk support against frozen 49B callbacks."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_compare49 import BUILD, conditional, dominates, inc, r, read, soft_path
from tools.codex_assets.iford_eval47 import adjacent

REF = BUILD/"iford-gate49"
KEY = "joint/45/0.995/0.55"


def replay(path, models, frozen, *, replacement=None, return_hits=False, replace_part="both",
           head_overrides=None, observe=None):
    with np.load(path) as d:
        info = json.loads(str(d["info"]))
        w, t, q, h = (d[key] for key in ("w","t","q","h"))
    name, shift = path.stem.split("-")
    shift = int(shift)
    old = BUILD/"iford-gate45"
    with np.load(old/f"{name}.npz") as ref:
        spans = json.loads(str(ref["spans"]))
        if (info["engine"] != inc.L5_DIGEST or info["original"] != str(ref["pcm"])
                or [[a+shift,b+shift,k,s] for a,b,k,s in spans] != info["spans"]
                or np.any(np.diff(t) <= 0)):
            raise ValueError("wrong trace identity")
    if replacement is not None:
        trace, digest = replacement
        with np.load(trace) as alt:
            if (str(alt["engine"]) != digest or not np.array_equal(t,alt["t"])
                    or str(alt["pcm"]) != info["pcm"] or alt["q"].shape != q.shape
                    or alt["h"].shape != h.shape):
                raise ValueError("candidate trace mismatch")
            if replace_part not in ("both","posterior","embedding"):
                raise ValueError("unknown stream component")
            if replace_part != "embedding":
                q = alt["q"]
            if replace_part != "posterior":
                h = alt["h"]
    seq, word = r.old.scores(q,h,read(r.BASE/"classifier.json")["model"])
    paths = list(r.old.aligned(w,t,seq))
    win = r.old.support(w,info["requests"],info["scores"])
    rescue = {b:k for b,k,x,y,z in r.old.corroborated(paths,win) if x>=.45 and y>=.30 and z>=.50}
    rescue.update({b:k for b,k,x,y in paths if x>=.25 and y>=.55})
    pair = np.minimum(w[:-1,1:],w[1:,1:])
    peaks = np.stack([pair[max(0,2*b-31):2*b+1].max(0) for b in t])
    def predict(p):
        if head_overrides and p in head_overrides:
            return r.temporal.predict(head_overrides[p],q,h)
        return r.temporal.predict(read(p),q,h)
    prop = r.proposals
    base = dict(info["events"])
    stream = prop(t,np.sqrt(seq*word),(.60,.70))
    soft = soft_path(q)
    def verify(values, threshold, support):
        return conditional(t,values,info["requests"],set(info["busy"]),
                           {int(k):v for k,v in info["scores"].items()},threshold,support,False)[0]
    branches = dict(verified=verify(soft,.55,.50),
                    large=prop(t,predict(BUILD/"iford-gate46/large-45.json"),.999),
                    control=prop(t,np.sqrt(peaks*predict(old/"control.json")),.7),
                    continuous=prop(t,predict(old/"continuous/seed2.json"),.999),
                    sequence=prop(t,seq,.70), rescue=rescue)
    common = {b:k for branch in branches.values() for b,k in branch.items()}
    original_scores = predict(REF/"expanded-45.json")
    original = prop(t,original_scores,.995)
    if observe is not None:
        observe(info["spans"],dict(primary=base,stream=stream,expanded=original,**branches),
                r.old.combine(base,stream,{**original,**common}))
    cache = {}
    def evaluate(extra):
        events = r.old.combine(base,stream,{**extra,**common})
        key = tuple(map(tuple,events))
        if key not in cache:
            trials = r.old.bench.r.split(dict(events=[k for _,k in events],
                hit_blocks=[i for i,_ in events],confirm_blocks=[]), info["spans"])
            hits = {i for i,row in enumerate(trials) if row["label"]>0 and row["events"]==[row["label"]]}
            cache[key] = (r.metrics(events,info["spans"],info["names"]),hits)
        return cache[key]
    baseline, good = evaluate(original)
    if frozen is not None and baseline != frozen[KEY][:6]:
        raise ValueError(("49B drift",path,baseline,frozen[KEY]))
    if return_hits:
        return baseline, good
    report = {"baseline":baseline+[0]}
    def score(label,extra):
        metrics, hits = evaluate(extra)
        report[label] = metrics+[len(good-hits)]
    if not models:
        for key, support in (("sequence",seq),("primary",peaks),("soft",soft),("word",word)):
            for floor in (.9,.95,.98,.99):
                for support_min in (.1,.2,.3,.4,.5,.6):
                    supported = np.where(support>=support_min,original_scores,0.)
                    score(f"reuse/{key}/{floor}/{support_min}",
                          {**prop(t,supported,floor),**original})
        return report
    for label,model in models.items():
        new = r.temporal.predict(model,q,h)
        for floor in (.98,.99,.995,.999):
            event = prop(t,new,floor)
            score(f"{label}/replace/{floor}",event)
            score(f"{label}/add/{floor}",{**event,**original})
        for limit in (.45,.55,.65,.75):
            for kind,values in (("cross",adjacent(soft,new)),("same",np.sqrt(soft*new))):
                event = verify(values,limit,.50)
                score(f"{label}/{kind}/{limit}",{**event,**original})
    for limit in (.4,.5,.6,.7):
        for support in (.5,.6,.7):
            event = verify(adjacent(seq,word),limit,support)
            score(f"prior/{limit}/{support}",{**event,**original})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--mined",action="store_true")
    group.add_argument("--reuse",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    r.torch.set_num_threads(1)
    modes = ("mine","weak") if args.mined else ("qat","paired")
    models = {}
    for mode in (() if args.reuse else modes):
        for seed in (45,2346,3407):
            key = f"{mode}-{seed}"
            model = read(args.root/(key+".json"))
            if (model["mode"] != mode or model["seed"] != seed or
                    model["inputs"] != read(REF/"expanded-45.json")["inputs"]):
                raise ValueError("model metadata mismatch")
            models[key] = model
    frozen = read(REF/"comparison.json")
    traces = sorted(REF.glob("*.npz"))
    if len(traces)!=28 or {x.stem for x in traces}!=set(frozen):
        raise ValueError("missing phase")
    rows = {f.stem:replay(f,models,frozen[f.stem]) for f in traces}
    best = []
    for key in next(iter(rows.values())):
        if all(dominates(v[key],v["baseline"]) for v in rows.values()):
            gains = [sum(v[key][i]-v["baseline"][i] for v in rows.values()) for i in (0,1)]
            if sum(gains):
                best.append((sum(gains),key,gains))
    print("improved",len(best),sorted(best,reverse=True)[:12],flush=True)
    hold = replay(REF/"hold/transfer-3.npz",models,None)
    print("extra phase",hold["baseline"],[k for _,k,_ in best if not dominates(hold[k],hold["baseline"])])
    checks = {}
    if args.reuse:
        key = "reuse/soft/0.98/0.4"
        for name in ("mixed","speech","repeat","transfer","clean","background","overlap"):
            path = args.root/f"{name}-1.npz"
            if args.dry_run and not path.exists():
                continue
            row = replay(path,{},None)
            checks[name] = {k:row[k] for k in ("baseline",key)}
            print(name,checks[name])
        print("changed",[(n,v["baseline"],v[key]) for n,v in rows.items() if v["baseline"]!=v[key]])
    if not args.dry_run:
        filename = "reuse.json" if args.reuse else ("mined.json" if args.mined else "comparison.json")
        with (args.root/filename).open("x") as f:
            json.dump(dict(rows=rows,hold=hold,checks=checks),f,allow_nan=False)


if __name__ == "__main__":
    main()
