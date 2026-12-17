"""Fit bypass thresholds on negative events only. Keep the verifier fixed."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.codex_assets.iford_gate35 import decide,bench
from tools.codex_assets.iford_teacher_check import SUITES


def select(streams):
    # Minimize total thresholds, tie-break on worst and then repeat cutoff.
    feasible = []
    for x in range(50,102):
        for y in range(50,102):
            if all(a[x]+b[y]<=cap for a,b,cap in streams):
                feasible.append((x,y))
    return min(feasible,key=lambda t:(sum(t),max(t),t[1]),default=None)


def evaluate(root,prefix):
    tables,inputs = [],{}
    identity = None
    for s,cap in zip(SUITES,(13,22,12,None)):
        data = json.loads((root/(prefix+s+".json")).read_text())
        if data.get("direct"):
            raise ValueError("cannot recalibrate frozen decisions")
        signature = tuple(data[k] for k in ("model","engine","floor","delay"))
        if identity is not None and signature!=identity:
            raise ValueError("inconsistent cascade")
        identity = signature
        ref = json.loads((ROOT/"build/iford-bench31"/("mx-"+s+".json")).read_text())
        if ref["pcm"]!=data["pcm"]:
            raise ValueError("PCM drift")
        spans = ref["slots"]
        rows = data["rows"]
        inputs[s] = (rows,spans,ref["names"])
        if cap is not None:
            negative = {i for lo,hi,k,_ in spans if k<=0 for i in range(lo,hi)}
            per_word = [{},{}]
            for threshold in range(50,102):
                events = decide(rows,[threshold/100]*2)
                for j in (1,2):
                    per_word[j-1][threshold] = sum(i in negative and w==j for i,w in events)
            tables.append((*per_word,cap))
    limits = select(tables)
    if not limits:
        raise ValueError("no feasible operating point")
    direct = [t/100 for t in limits]
    result = dict(identity=identity,thresholds=limits)
    for s,(rows,spans,names) in inputs.items():
        events = decide(rows,direct)
        result[s] = dict(bench.summary(events,spans,names),proposals=len(rows),
                         checks=sum(p<direct[w-1] for _,_,w,p,_ in rows))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prefix",nargs="+",required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    results = {k:evaluate(a.root,k) for k in a.prefix}
    for k,v in results.items():
        print(k,v["thresholds"],[(v[s]["hits"],v[s]["false_events"],v[s]["checks"]) for s in SUITES])
    if not a.dry_run:
        with (a.output or a.root/"cascade.json").open("x") as f:
            json.dump(results,f,indent=2)


if __name__=="__main__":
    main()
