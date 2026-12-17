"""Pair synthetic teacher ablations with frozen input and negative-count budgets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITES = ("mixed","speech","transfer","repeat")


def feasible(curves):
    for t in range(30,100):
        if all(curves[k][str(t)]["false_events"]<=n
               for k,n in zip(SUITES,(13,22,12))):
            yield t


def select(curves):
    # Use only negative events. A missing operating point is a failure.
    return next(feasible(curves), None)


def repeat_diagnostic(curves):
    # Retrospective upper bounds on this grid only. Never choose a threshold here.
    hits = {t: curves["mixed"][str(t)]["hits"][1] for t in range(30,100)}
    return dict(unrestricted=max(hits.values()),
                budget=max((hits[t] for t in feasible(curves)), default=None))


def metrics(curves, t):
    mixed,speech,transfer,repeat = [curves[k][str(t)] for k in SUITES]
    return dict(threshold=t, noisy=mixed["hits"], repeat=repeat["hits"][1],
                transfer=sum(transfer["hits"]),
                false=[m["false_events"] for m in (mixed,speech,transfer)])


def read(path):
    return json.loads(path.read_text())


def verify(root, baseline, prefixes, targets=None):
    targets = targets or root/"targets"
    cache = read(targets/"teachers.json")
    if sha256((targets/"teachers.pt").read_bytes()).hexdigest()!=cache["digest"]:
        raise ValueError("cache drift")
    streams = {}
    result = {}
    for prefix in prefixes:
        reports = {s:read(root/f"{prefix}{s}.json") for s in SUITES}
        for s,report in reports.items():
            base = read(baseline/f"mx-{s}.json")
            if (report["slots"]!=base["slots"] or report["pcm"]!=base["pcm"] or
                    report["models"].keys()!=reports["mixed"]["models"].keys()):
                raise ValueError("input or model set drift")
        for name in reports["mixed"]["models"]:
            if name=="qdq":
                # The packed graph has no separate train.json and no threshold scan.
                continue
            if name in result:
                raise ValueError("duplicate run")
            meta = read(root/name/"train.json")
            if (meta["pcm"]!=cache["pcm"] or meta["targets"]!=cache["digest"] or
                    meta["sequence"]!=streams.setdefault(meta["seed"],meta["sequence"])):
                raise ValueError("training stream drift")
            digest = sha256((root/name/"word.pt").read_bytes()).hexdigest()
            curves = {}
            for s,report in reports.items():
                item = report["models"][name]
                if digest!=item["model"] or item["curve"]["50"]!=item["metrics"]:
                    raise ValueError("model or score mismatch")
                curves[s] = item["curve"]
            t = select(curves)
            result[name] = dict(model=digest, fixed=metrics(curves,50),
                                noisy_repeat_max=repeat_diagnostic(curves),
                                budget=metrics(curves,t) if t else None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--baseline",type=Path,default=ROOT/"build/iford-bench31")
    p.add_argument("--prefix",nargs="+",required=True)
    p.add_argument("--targets",type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    result = verify(a.root,a.baseline,a.prefix,a.targets)
    for k,v in result.items():
        print(k,v["fixed"],v["budget"])
    if not a.dry_run:
        with (a.root/"summary.json").open("x") as f:
            json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
