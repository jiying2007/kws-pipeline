"""Compare per-trial events and verifier budget without pooling away regressions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_chain56 import events_report,NAMES,REF,read


def diagnose(old,new,spans):
    def hits(row):
        return {i:next(b for b,w in row["events"] if spans[i][0]<=b<spans[i][1] and w==spans[i][2])
                for i in row["good"]}
    ref,cur = hits(old),hits(new)
    activity = new["activity"]
    if len(activity)!=len(spans) or any(sum(a[k] for a in activity)!=new[m]
            for k,m in (("requests","requests"),("checked","checks"),("extra","extra"))):
        raise ValueError("inconsistent trial activity")
    result = {}
    for word in (1,2):
        d = Counter()
        shifts = []
        for i,(_,_,label,_) in enumerate(spans):
            if label!=word:
                continue
            d["trials"]+=1
            a = activity[i]
            if i in cur:
                d["hits"]+=1
                if i in ref:
                    shifts.append(40*(cur[i]-ref[i]))
            elif a["targeted"]:
                d["failed_with_target_request"]+=1
            elif a["requests"]:
                d["failed_other_or_scan_only"]+=1
            else:
                d["failed_without_request"]+=1
        result[word] = dict(counts=dict(d),paired_shift_ms=shifts)
    return result


def compare(old,new,spans):
    def false_counts(row):
        counts = Counter()
        for b,w in row["events"]:
            i = next(i for i,(lo,hi,_,_) in enumerate(spans) if lo<=b<hi)
            if spans[i][2]<=0:
                counts[(i,w)] += 1
        return counts
    added = false_counts(new)-false_counts(old)
    return dict(delta=[v-b for b,v in zip(old["metrics"],new["metrics"])],
                gained=sorted(set(new["good"])-set(old["good"])),
                lost=sorted(set(old["good"])-set(new["good"])),
                extra_false=[[i,w,n] for (i,w),n in sorted(added.items())])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    totals,detail = {},{}
    counts = Counter()
    blocks = 0
    for name in NAMES:
        with np.load(REF/f"{name}-0.npz") as d:
            info = json.loads(str(d["info"]))
        spans = info["spans"]
        counts.update(v[2] for v in spans)
        blocks += spans[-1][1]
        row = read(args.root/f"chain-{name}-trained.json")
        prior = read(args.root/f"chain-{name}.json")
        if not all({a:b for a,b in row[k].items() if a!="activity"}==v for k,v in prior.items()):
            raise ValueError("non-reproducible baseline "+name)
        if set(row)!={"old","dual","restore","old-primary","dual-primary",
                      "control","feedback","teacher","control55","feedback55","teacher55",
                      "old_scan","dual_scan"}:
            raise ValueError("missing ablation")
        calibrated = read(args.root/f"chain-{name}-calibrated.json")
        if set(calibrated)!={"old_cal","dual_cal","teacher_cal"}:
            raise ValueError("missing scan head")
        row.update(calibrated)
        detail[name] = {}
        for key,v in row.items():
            check = events_report(v["events"],spans,info["names"])
            if any(v[i]!=x for i,x in check.items()):
                raise ValueError("event report mismatch")
            base = row["old-primary" if key.endswith("-primary") else "old"]
            change = compare(base,v,spans)
            if not key.endswith("-primary"):
                change["words"] = diagnose(base,v,spans)
            detail[name][key] = change
            s = totals.setdefault(key,dict(metrics=[0]*6,lost=0,gained=0,extra_false=0,checks=0,
                                           requests=0,deferred=0,regressed=[]))
            s["metrics"] = [a+b for a,b in zip(s["metrics"],v["metrics"])]
            for j in ("lost","gained"):
                s[j] += len(change[j])
            for j in ("checks","deferred","requests"):
                s[j] += v.get(j,0)
            s["extra_false"] += sum(n for _,_,n in change["extra_false"])
            if change["lost"] or change["extra_false"] or any(v>0 for v in change["delta"][2:]):
                s["regressed"].append(name)
    print("blocks",blocks,"trials",dict(counts))
    for k,v in totals.items():
        print(k,v["metrics"],v["lost"],v["gained"],v["extra_false"],v["checks"],v["regressed"])
    if not args.dry_run:
        with (args.root/"summary.json").open("x") as f:
            json.dump(dict(blocks=blocks,trials=counts,totals=totals,changes=detail),f,allow_nan=False)


if __name__=="__main__":
    main()
