"""Freeze the 42 prior streams and report the untouched playback phase separately."""
import argparse
from pathlib import Path
import json
from collections import Counter
from tools.codex_assets.iford_adapt52 import REF, HEADS, BUILD, inc, read, replay, torch, dominates


def negative_peaks(root, bank, models):
    peaks = dict.fromkeys(models, 0.)
    seen = set()
    prefix = "hardneg" if bank else "negative"
    for i in range(3):
        rows = read(root/f"{prefix}{i}.json")
        reference = read(REF/f"negative{i}.json")
        if len(rows)!=5 or len(reference)!=5:
            raise ValueError("unexpected shard length")
        for row, old in zip(rows, reference):
            group = row["group"]
            if group in seen or any(row[k] != old[k] for k in ("group","samples","pcm")):
                raise ValueError("negative audio drift")
            seen.add(group)
            for key in models:
                values = row["maxima"][key]
                if len(values)!=2 or not all(0 <= v <= 1 for v in values):
                    raise ValueError("invalid negative peak")
                peaks[key] = max(peaks[key], *values)
    if seen != set(map(str,range(15))):
        raise ValueError("incomplete negative groups")
    return peaks


def regressions(rows, key):
    # Never compensate a miss or extra false trigger with a gain at another offset.
    return [name for name,row in rows.items()
            if row[key][6] or any(row[key][i] > row["base"][i] for i in range(2,6))
            or any(row[key][i] < row["base"][i] for i in (0,1))]


def attribute(spans, branches, events):
    counts = [Counter(), Counter()]
    for start,end,k,_ in spans:
        if k not in (1,2):
            continue
        c = counts[k-1]
        c["trials"] += 1
        found = [name for name,branch in branches.items()
                 if any(start<=b<end and word==k for b,word in branch.items())]
        for name in found:
            c[name] += 1
        actual = [word for b,word in events if start<=b<end]
        if actual == [k]:
            c["correct"] += 1
        elif k in actual:
            c["extra_event"] += 1
        elif found:
            c["filtered"] += 1
        else:
            c["no_correct_proposal"] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--bank",action="store_true")
    p.add_argument("--audit",action="store_true",help="check completed replay and held-out negatives")
    p.add_argument("--attribute",action="store_true",help="summarize baseline proposals before merging")
    args = p.parse_args()
    torch.set_num_threads(1)
    models = {}
    hashes = [inc.sha256((args.root/f"pairs{i}.pt").read_bytes()).hexdigest() for i in range(4)]
    for mode in (("bank",) if args.bank else ("control","joint")):
        for seed in (45,2346,3407):
            key = f"{mode}-{seed}"
            model = read(args.root/(key+".json"))
            if (model["inputs"]!=hashes or model["seed"]!=seed or model["paired"]!=(mode!="control")
                    or model.get("bank",False)!=args.bank
                    or model["parent"]!=inc.sha256(HEADS[2].read_bytes()).hexdigest()):
                raise ValueError("wrong model identity")
            models[key] = model
    paths = sorted(REF.glob("*.npz"))+[REF/"hold/transfer-3.npz"]
    paths += sorted((BUILD/"iford-gate50").glob("*-1.npz"))
    paths += sorted((BUILD/"iford-gate52/hold").glob("*.npz"))
    frozen = read(BUILD/"iford-gate52/pair/result.json")["rows"]
    if len(paths)!=42 or {v.stem for v in paths}!=set(frozen):
        raise ValueError("wrong stream set")
    extra = [args.root/"hold"/f"{name}-7.npz" for name in ("clean","background","overlap")]
    if args.audit:
        peaks = negative_peaks(args.root,args.bank,models)
        rows = read(args.root/("bank.json" if args.bank else "evaluation.json"))
        if set(rows)!={p.stem for p in paths+extra} or any(rows[n]["base"]!=v["base"]+[0,0]
                                                           for n,v in frozen.items()):
            raise ValueError("replay drift")
        for key in models:
            gains = [sum(r[key][i]-r["base"][i] for r in rows.values()) for i in (0,1)]
            failed = regressions(rows,key)
            print(key, "gains", gains, "regressed", failed, "peak", peaks[key],
                  "both_improved_without_regression", not failed and min(gains)>0 and peaks[key]<.999)
        return
    if args.dry_run:
        return
    if args.attribute:
        expected = read(args.root/"evaluation.json")
        detail = {}
        for path in paths+extra:
            def collect(spans,branches,events):
                detail[path.stem] = attribute(spans,branches,events)
            base,_ = replay(path,{},None,return_hits=True,observe=collect)
            if base!=expected[path.stem]["base"][:6] or base[:2]!=[c["correct"] for c in detail[path.stem]]:
                raise ValueError("baseline trial drift")
        for k in range(2):
            print(sum((v[k] for v in detail.values()),Counter()))
        with (args.root/"branches.json").open("x") as f:
            json.dump(detail,f)
        return
    rows = {}
    for path in paths+extra:
        base,good = replay(path,{},None,return_hits=True)
        if path in paths and base!=frozen[path.stem]["base"]:
            raise ValueError("49B metrics changed")
        item = {"base":base+[0,0]}
        for key,model in models.items():
            metrics,hits = replay(path,{},None,return_hits=True,head_overrides={HEADS[2]:model})
            item[key] = metrics+[len(good-hits),len(hits-good)]
        rows[path.stem] = item
    for key in models:
        for subset in (paths,extra):
            values = [rows[f.stem] for f in subset]
            print(key,len(values),[sum(x[key][i]-x["base"][i] for x in values)
                                   for i in (0,1,2,3,6,7)],
                  all(dominates(x[key][:7],x["base"][:7]) for x in values))
    with (args.root/("bank.json" if args.bank else "evaluation.json")).open("x") as f:
        json.dump(rows,f,allow_nan=False)


if __name__=="__main__":
    main()
