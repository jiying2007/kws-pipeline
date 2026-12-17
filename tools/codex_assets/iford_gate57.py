"""Protect original per-trial hits and count new false events by word and interval."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_report57 import read,REF,NAMES,compare,events_report

WATCH = {"repeat":(10,49),"overlap":(22,),"mixed":(45,52),"speech":(15,)}


def compare_trials(base,candidate,spans,names):
    left,right = [events_report(row["events"],spans,names) for row in (base,candidate)]
    result = compare(left,right,spans)
    def mistakes(row):
        return {i for i,(_,_,k,_) in enumerate(spans)
                if k>0 and i not in row["good"] and any(spans[i][0]<=b<spans[i][1] for b,w in row["events"])}
    result["new_wrong"] = sorted(mistakes(right)-mistakes(left))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--candidate",choices=["candidate57","candidate56","old57"],default="candidate57")
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    rows = read(a.root/"full.json")
    if set(rows)!=set(NAMES):
        raise ValueError("incomplete comparison")
    detail,watch = {},[]
    for name in NAMES:
        with np.load(REF/f"{name}-0.npz") as f:
            info = json.loads(str(f["info"]))
        spans,names = info["spans"],info["names"]
        data = rows[name]
        detail[name] = compare_trials(data["old56"],data[a.candidate],spans,names)
        for i in WATCH.get(name,()):
            lo,hi,label,digest = spans[i]
            events = {key:[[b-lo,w] for b,w in row["events"] if lo<=b<hi] for key,row in data.items()}
            watch.append(dict(suite=name,index=i,label=label,pcm=digest,events=events))
    no_regression = not any(row[k] for row in detail.values() for k in ("extra_false","lost","new_wrong"))
    result = dict(no_regression=no_regression,gains=sum(len(v["gained"]) for v in detail.values()),
                  watch=watch,changes=detail)
    print(a.candidate,no_regression,result["gains"])
    if not a.dry_run:
        with (a.root/f"gate-{a.candidate}.json").open("x") as f:
            json.dump(result,f,allow_nan=False)


if __name__=="__main__":
    main()
