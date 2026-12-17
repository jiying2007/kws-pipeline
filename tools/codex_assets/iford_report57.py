"""Per-trial gate against the calibrated nine-output predecessor. Offline evidence only."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_chain56 import REF,events_report,read,NAMES
from tools.codex_assets.iford_report56 import compare
from tools.codex_assets.iford_replay57 import BASE


def summarize(rows,trials,baseline):
    totals = {}
    for name,models in rows.items():
        info = trials[name]
        spans = info["spans"]
        for key,row in models.items():
            measured = events_report(row["events"],spans,info["names"])
            if any(row[k]!=v for k,v in measured.items()):
                raise ValueError("bad counts")
            diff = compare(models[baseline],row,spans)
            if diff!=row.get("change",diff):
                raise ValueError("trial delta drift")
            item = totals.setdefault(key,dict(metrics=[0]*6,checks=0,gained=0,lost=0,extra_false=0))
            item["metrics"] = [a+b for a,b in zip(item["metrics"],measured["metrics"])]
            item["checks"] += row.get("checks",0)
            item["gained"] += len(diff["gained"])
            item["lost"] += len(diff["lost"])
            item["extra_false"] += sum(v[-1] for v in diff["extra_false"])
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    root = args.root
    info = {}
    for name in NAMES:
        with np.load(REF/f"{name}-0.npz") as src:
            info[name] = json.loads(str(src["info"]))
    with np.load(root/"reserve-old.npz") as src:
        info["reserve"] = json.loads(str(src["info"]))
    data = {}
    for suite in ("full","reserve"):
        rows = read(root/f"{suite}.json")
        if set(rows)!=({"reserve"} if suite=="reserve" else set(NAMES)):
            raise ValueError("incomplete suite")
        for n,models in rows.items():
            if set(models)!={k+s for k in ("old","candidate") for s in ("_primary","56","57")}:
                raise ValueError("incomplete model set")
            if suite=="full":
                original = read(BASE/f"chain-{n}-calibrated.json")["old_cal"]
                if models["old56"]["events"]!=original["events"]:
                    raise ValueError("baseline drift")
        data[suite] = summarize(rows,info,"old56")
        print(suite,data[suite])
    for seed in (1212,2346):
        configs = [read(root/(m+str(seed))/"train.json") for m in ("control","joint","margin")]
        for k in ("seed","steps","sequence","windows","hard","sources","overlap","qat","teacher"):
            if any(c[k]!=configs[0][k] for c in configs):
                raise ValueError("confounded experiments")
    variants = ["old"]+[m+str(seed) for m in ("control","joint","margin") for seed in (1212,2346)]
    screens = {key:read(root/f"screen-{key}.json") for key in variants}
    for phase in ("float","qdq"):
        by_name = {n:{k:s[n][phase] for k,s in screens.items()} for n in NAMES}
        data[phase] = summarize(by_name,info,"old")
        negative = read(root/f"negative-{phase}.json")
        streams = negative["streams"]
        if len(streams)!=15 or sum(v["clips"] for v in streams)!=7006:
            raise ValueError("incomplete negative coverage")
        ids = [(v["pcm"],v["samples"]) for v in streams]
        if phase=="float":
            source = ids
        elif ids!=source:
            raise ValueError("unpaired negative streams")
        data["negative_"+phase] = {k:np.sum([v["counts"][k] for v in streams],axis=0).tolist()
                                   for k in negative["models"]}
        print(phase,data["negative_"+phase])
    data["negative_seconds"] = sum(n for _,n in source)/16000
    if not args.dry_run:
        with (root/"summary.json").open("x") as f:
            json.dump(data,f,allow_nan=False)


if __name__=="__main__":
    main()
