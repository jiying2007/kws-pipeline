"""Check frozen controls and emit per-trial paired outcomes for the host study."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.codex_assets.iford_bench import summary


def load(path):
    return json.loads(path.read_text())


def verify(root):
    old = ROOT/"build/iford-audit29"
    baseline = load(old/"mixed.json")
    baseline.setdefault("gapless",False)
    if load(root/"mixed.json")!=baseline:
        raise ValueError("acoustic28 drift")
    for tag, name in (("replay30","iford-word30"),("r30b","iford-word30b")):
        if (root/tag/"report.json").read_bytes()!=(ROOT/"build"/name/"mixed/report.json").read_bytes():
            raise ValueError("cached model drift")
    samples = {}
    for recipe in sorted(root.glob("*/train.json")):
        d = load(recipe)
        key = (d["seed"],d["steps"])
        if samples.setdefault(key,(d["sequence"],d["pcm"]))!=(d["sequence"],d["pcm"]):
            raise ValueError("training source or stream seed drift")
    result = {}
    for suite in ("repeat","mixed","speech","transfer"):
        control = load(old/(suite+".json"))
        spans = control["slots"]
        rows = control["results"]["continuous"]["rows"]
        table = [dict(label=r["label"],digest=r["pcm"],events={"28":r["events"]}) for r in rows]
        digest = None
        metrics = {}
        for prefix in ("mx","sh","seed","head","check","arch"):
            data = load(root/f"{prefix}-{suite}.json")
            if data["slots"]!=spans or data["pcm"]!=(digest or data["pcm"]):
                raise ValueError("suite mismatch")
            digest = data["pcm"]
            for name,item in data["models"].items():
                if summary(item["blocks"],spans,data["names"])!=item["metrics"]:
                    raise ValueError("incorrect event count")
                metrics[name] = item["metrics"]
                if "model" in item and isinstance(item["model"],str):
                    from hashlib import sha256
                    base = ROOT/"build" if name.startswith("iford-") else root
                    if item["model"]!=sha256((base/name/"word.pt").read_bytes()).hexdigest():
                        raise ValueError("student identity changed")
                for (start,end,*_),trial in zip(spans,table):
                    words = [word for block,word,*_ in item["blocks"] if start<=block<end]
                    if trial["events"].setdefault(name,words)!=words:
                        raise ValueError("inconsistent repeated replay")
        if load(root/f"ctc-{suite}.json")["slots"]!=spans:
            raise ValueError("offline suite drift")
        for name in ("iford-word30","iford-word30b"):
            saved = load(ROOT/"build"/name/suite/"report.json")["suites"][suite+"_continuous"]["rows"]
            if [t["events"][name] for t in table]!=[s["events"] for s in saved]:
                raise ValueError("full and cached mismatch")
        deltas = {}
        for name in metrics:
            per_word = {}
            for k in (1,2):
                changed = {"recovered":[],"lost":[]}
                for i,t in enumerate(table):
                    before,after = (t["events"][engine]==[k] for engine in ("28",name))
                    if t["label"]==k and before!=after:
                        changed["recovered" if after else "lost"].append(i)
                per_word[k] = changed
            deltas[name] = per_word
        result[suite] = dict(pcm=digest,metrics=metrics,delta=deltas,trials=table)
    return result


def budgets(root):
    """Screen using negative counts alone, never selecting by positive performance."""
    suites = ("mixed","speech","transfer","repeat")
    reports = [load(root/f"curve-{s}.json") for s in suites]
    for s,report in zip(suites,reports):
        if report["pcm"]!=load(root/f"mx-{s}.json")["pcm"]:
            raise ValueError("curve PCM mismatch")
    out = {}
    for name in reports[0]["models"]:
        curves = [report["models"][name]["curve"] for report in reports]
        accepted = [i for i in range(30,100) if all(
            c[str(i)]["false_events"]<=limit for c,limit in zip(curves,(13,22,12)))]
        if accepted:
            i = min(accepted)
            out[name] = dict(percent=i,results={s:c[str(i)] for s,c in zip(suites,curves)})
        else:
            out[name] = None
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    data = verify(a.root)
    print({k:len(v["trials"]) for k,v in data.items()})
    data["development_budget"] = budgets(a.root)
    if not a.dry_run:
        with (a.output or a.root/"paired-all.json").open("x") as file:
            json.dump(data,file,ensure_ascii=False)


if __name__=="__main__":
    main()
