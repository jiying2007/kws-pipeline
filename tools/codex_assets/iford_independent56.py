"""Counterfactual continuous FSMN scan replay. Never optimise on test labels."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_chain56 import NAMES,REF,read,events_report
from tools.codex_assets.iford_report56 import compare
from tools.codex_assets.iford_mine56 import HEAD


def scan_word(hard,soft,*,require_support=True,coef=None):
    if not max(hard):
        k = int(soft[1]>soft[0])
        return k+1 if soft[k]>=.75 else 0
    k = int(hard[1]>hard[0])
    if k and require_support:
        if coef is None:
            if soft[k]<float(np.float32(.90)):
                return 0
        else:
            score = coef[4]
            for w,x in zip(coef[:4],hard+soft):
                score += w*np.float32(x)
            if score<0:
                return 0
    return k+1 if hard[k]>=(.50 if k else float(np.float32(.60))) else 0


def combine(events,scans):
    base = dict(events)
    if len(base)!=len(events):
        raise ValueError("more than one callback per block")
    out,last = [],{}
    for b in sorted(base.keys()|scans.keys()):
        w = base.get(b,scans.get(b))
        if not w:
            continue
        extra = b not in base
        if w in last and b-last[w][0]<30 and (extra or last[w][1]):
            continue
        out.append([b,w])
        last[w] = (b,extra)
    return out


def load(root,name,info,*,require_support=True,coef=None):
    scores = {}
    n = info["spans"][-1][1]
    for part in range(4):
        blob = read(root/f"scans-{name}-{part}.json")
        if (blob["pcm"]!=info["pcm"] or blob["head"]!=HEAD or
            set(map(int,blob["scores"]))!=set(range(7+8*part,n,32))):
            raise ValueError("scan phase drift")
        for b,pair in blob["scores"].items():
            a = np.array(pair,dtype=np.float32)
            if a.shape!=(2,2) or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
                raise ValueError("bad scan posterior")
            scores[int(b)] = scan_word(*a.tolist(),require_support=require_support,coef=coef)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--calibrated",action="store_true")
    args = p.parse_args()
    coef = None
    if args.calibrated:
        coef = np.asarray(read(args.root/"calibration.json")["weights"],np.float32)
        if coef.shape!=(5,) or not np.isfinite(coef).all():
            raise ValueError("invalid calibration")
    totals,detail = {},{}
    for name in NAMES:
        with np.load(REF/f"{name}-0.npz") as d:
            info = json.loads(str(d["info"]))
        base = read(args.root/f"chain-{name}.json")["old"]
        detail[name] = {}
        for support,stride,phase in ((True,8,7),(True,16,7),(True,16,15),(False,8,7),
                                    (False,16,7),(False,16,15)):
            if args.calibrated and not support:
                continue
            scores = load(args.root,name,info,require_support=support,coef=coef)
            chosen = {b:w for b,w in scores.items() if b%stride==phase}
            for joint in (False,True):
                k = ("plus" if joint else "solo")+f"-{stride}-{phase}"
                if not support:
                    k += "-no-veto"
                events = combine(base["events"] if joint else [],chosen)
                row = events_report(events,info["spans"],info["names"])
                delta = compare(base,row,info["spans"])
                detail[name][k] = dict(metrics=row["metrics"],changes=delta)
                v = totals.setdefault(k,dict(metrics=[0]*6,checks=0,lost=0,gained=0,extra_false=0))
                v["metrics"] = [a+b for a,b in zip(v["metrics"],row["metrics"])]
                v["checks"] += len(chosen)
                for j in ("lost","gained"):
                    v[j] += len(delta[j])
                v["extra_false"] += sum(c for _,_,c in delta["extra_false"])
    for k,v in totals.items():
        print(k,v)
    if not args.dry_run:
        dest = "independent-calibrated.json" if args.calibrated else "independent.json"
        with (args.root/dest).open("x") as f:
            json.dump(dict(totals=totals,detail=detail),f,allow_nan=False)


if __name__=="__main__":
    main()
