"""Frozen Gate46 replay: scan veto, causal inter-chunk fusion and ablations."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets import iford_replay45 as r
from tools.codex_assets.iford_select46 import read, dominates


def adjacent(seq, word):
    if seq.shape != word.shape or len(seq)==0:
        raise ValueError("bad stream")
    result = np.zeros_like(seq)
    result[1:] = np.sqrt(np.maximum(seq[1:]*word[:-1],seq[:-1]*word[1:]))
    return result


def replay():
    root = r.ROOT/"build/iford-gate45"
    prev = r.ROOT/"build/iford-gate46"
    ref = read(prev/"large.json")["large-45/word/0.999"]
    heads = [read(f) for f in (root/"control.json",root/"continuous/seed2.json",prev/"large-45.json")]
    result = {}
    for group in ("mixed","speech","transfer","repeat","playback"):
        for name,src in read(r.BASE/f"s02{group}.json")["results"].items():
            run = src["runs"]["gate42"]
            with np.load(root/f"{name}.npz") as d:
                if str(d["pcm"])!=src["pcm"] or json.loads(str(d["fixed"]))!=run["events"]:
                    raise ValueError("input or event drift")
                t,q,h,seq,word,peaks = [d[k] for k in ("t","q","h","seq","word","peaks")]
                spans,names,rescue = [json.loads(str(d[k])) for k in ("spans","names","rescue")]
            base = dict(run["events"])
            stream = r.proposals(t,np.sqrt(seq*word),(.60,.70))
            a,b,c = [r.temporal.predict(m,q,h) for m in heads]
            acoustic = r.proposals(t,c,.999)
            acoustic.update(r.proposals(t,b,.999))
            acoustic.update(r.proposals(t,seq,.70))
            extra = r.proposals(t,c,.999)
            extra.update(r.proposals(t,np.sqrt(peaks*a),.70))
            extra.update(r.proposals(t,b,.999))
            extra.update(r.proposals(t,seq,.70))
            extra.update(dict(rescue))
            scans = {i:src["scores"][str(i)] for i in run["requests"] if i not in dict(run["candidates"])}
            if any(i%15!=14 for i in scans):
                raise ValueError("unexpected scan phase")
            def score(label, adds, standalone=False):
                rows = r.old.combine({} if standalone else base,stream,
                                     {**adds, **(acoustic if standalone else extra)})
                result.setdefault(label,{})[name] = r.metrics(rows,spans,names)
            score("baseline",{})
            if result["baseline"][name]!=ref[name]:
                raise ValueError(("baseline drift",name))
            score("stream-only",{},True)
            cross = adjacent(seq,word)
            for level in (.50,.55,.60,.65,.70,.75,.80,.85):
                score(f"cross-{level}",r.proposals(t,cross,level))
            for threshold in (0.,.40,.50,.55,.575,.60,.61,.62,.65,.7,.8,.90):
                hits = {i:2 for i,(hard,soft) in scans.items()
                        if hard[1]>hard[0] and hard[1]>=.50 and soft[1]>=threshold}
                score(f"hard-{threshold}",hits)
                for first,second in ((.75,.75),(.65,.75),(.70,.70),(.70,.60),(.65,.65),(.6,.6)):
                    soft_hits = {i:int(np.argmax(soft))+1 for i,(hard,soft) in scans.items()
                                 if not max(hard) and max(soft)>=(first,second)[np.argmax(soft)]}
                    for floor in (.55,.60,.65,.70,.75,.80,1.01):
                        score(f"{threshold}/{first}/{second}/{floor}",
                              {**r.proposals(t,cross,floor),**soft_hits,**hits})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    data = replay()
    ref = data["baseline"]
    best = sorted((sum(sum(row[:2])-sum(ref[n][:2]) for n,row in rows.items()),k)
                  for k,rows in data.items() if rows!=ref and all(
                      dominates(row,ref[n]) for n,row in rows.items()))
    print(len(data),len(best),best[-8:])
    for key in ("baseline","stream-only","hard-0.0","hard-0.6","cross-0.6"):
        print(key,{n:v[:4] for n,v in data[key].items()})
    if not a.dry_run:
        if not a.output:
            p.error("need output")
        with a.output.open("x") as f:
            json.dump(data,f)


if __name__=="__main__":
    main()
