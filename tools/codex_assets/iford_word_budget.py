"""Development-only per-word calibration under frozen per-class event caps."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.codex_assets.iford_teacher_check import SUITES


def candidates(scores):
    previous, value = 0, 0.
    pairs = []
    for i,row in enumerate(scores):
        word = 1 if row[1]>row[2] else 2
        if row[word]<=row[0]:
            word = 0
        if word and previous==word:
            pairs.append([i,word,min(value,row[word])])
        previous,value = word,row[word]
    return pairs


def sustained(pairs, frames):
    """An N-frame run has N-1 consecutive overlapping two-frame pairs."""
    if frames<2:
        raise ValueError("at least two frames required")
    window = []
    for i,w,p in pairs:
        if window and (i!=window[-1][0]+1 or w!=window[-1][1]):
            window.clear()
        window.append((i,w,p))
        if len(window)==frames-1:
            yield [i,w,min(row[2] for row in window)]
            window.pop(0)


def replay(pairs, thresholds):
    ready = 0
    events = []
    for i,w,p in pairs:
        if i>=ready and p>=thresholds[w-1]/100:
            events.append([i//2,w])
            ready = i+30
    return events


def fit(streams):
    # Minimize sum, then worst threshold, then favor repeat sensitivity.
    grid = sorted(((a,b) for a in range(30,100) for b in range(30,100)),
                  key=lambda t:(sum(t),max(t),t[1]))
    for limits in grid:
        for pairs,negative,caps in streams:
            counts = [0,0]
            for block,word in replay(pairs,limits):
                if block in negative:
                    counts[word-1]+=1
                    if counts[word-1]>caps[word-1]:
                        break
            else:
                continue
            break
        else:
            return limits
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prefix",required=True)
    p.add_argument("--frames",type=int,choices=(2,3,4,5,6),default=2)
    p.add_argument("--frozen",type=Path,help="replay existing cutoffs on a reordered stream")
    p.add_argument("--quantized",action="store_true",help="include QDQ replay at frozen FP32 cutoffs")
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if a.quantized and not a.frozen:
        p.error("QDQ comparison requires frozen cutoffs")
    from tools.codex_assets.iford_bench import summary
    def read(path):
        return json.loads(path.read_text())
    streams = {}
    caps = {}
    frozen = read(a.frozen) if a.frozen else None
    for s in SUITES:
        r = read(a.root/(a.prefix+s+".json"))
        base = read(ROOT/"build/iford-audit29"/(s+".json"))
        if frozen is not None and not a.quantized:
            expected = [slot[2:] for slot in reversed(base["slots"])]
            if r["scenario"]!="reverse" or [slot[2:] for slot in r["slots"]]!=expected:
                raise ValueError("expected reversed source clips")
        elif r["slots"]!=base["slots"] or r["pcm"]!=read(ROOT/"build/iford-bench31"/("mx-"+s+".json"))["pcm"]:
            raise ValueError("input drift")
        if streams and r["models"].keys()!=streams["mixed"]["models"].keys():
            raise ValueError("model set drift")
        streams[s] = r
        rows = base["results"]["continuous"]["rows"]
        caps[s] = [sum(row["events"].count(k) for row in rows if row["label"]<=0) for k in (1,2)]
    if list(caps.values())!=[[0,13],[4,18],[0,12],[0,0]]:
        raise ValueError("reference drift")
    result = {}
    for name,model in streams["mixed"]["models"].items():
        source = name
        if name=="qdq":
            if not a.quantized or len(streams["mixed"]["models"])!=2:
                raise ValueError("expected paired FP32 and QDQ reports")
            source = next(n for n in streams["mixed"]["models"] if n!="qdq")
        digest = streams["mixed"]["models"][source]["model"]
        data = []
        for s,r in streams.items():
            item = r["models"][name]
            if (item.get("model")!=model.get("model") or item.get("graph")!=model.get("graph")
                    or replay(item["pairs"],(50,50))!=item["blocks"]):
                raise ValueError("model or decoder drift")
            item["pairs"] = list(sustained(item["pairs"],a.frames))
            if s!="repeat":
                negative = {i for lo,hi,k,_ in r["slots"] if k<=0 for i in range(lo,hi)}
                data.append((item["pairs"],negative,caps[s]))
        if frozen is not None:
            if frozen[source]["model"]!=digest or frozen[source].get("frames",2)!=a.frames:
                raise ValueError("frozen model mismatch")
            limits = frozen[source]["thresholds"]
        else:
            limits = fit(data)
        entry = dict(thresholds=limits,model=digest,frames=a.frames)
        if name=="qdq":
            entry["graph"] = model["graph"]
        if limits:
            for s,r in streams.items():
                events = replay(r["models"][name]["pairs"],limits)
                entry[s] = summary(events,r["slots"],r["names"])
        result[name] = entry
        print(name,limits,[(entry[s]["hits"],entry[s]["false_events"]) for s in SUITES] if limits else [])
    if a.quantized and "qdq" not in result:
        raise ValueError("missing QDQ graph")
    if not a.dry_run:
        suffix = "" if a.frames==2 else str(a.frames)
        with (a.root/(a.prefix+"budget"+suffix+".json")).open("x") as f:
            json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
