"""Merge continuous FSMN events with the frozen 42B trace on identical PCM."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_heads41 import predict
from tools.codex_assets.iford_joint37 import bench


def sequence_scores(q):
    # Ordered four-onset Viterbi paths. One row cannot emit two syllables.
    if q.ndim!=3 or q.shape[1:]!=(10,5) or not np.isfinite(q).all() or (q<0).any() or (q>1).any():
        raise ValueError("invalid posteriors")
    state=np.zeros((2,3))
    path=np.zeros((len(q),2))
    for i,chunk in enumerate(q):
        for p in chunk:
            for k,(first,second) in enumerate(((1,2),(3,4))):
                a=state[k]
                path[i,k]=max(path[i,k],a[2]*p[4])
                a[2]=max(.92*a[2],a[1]*p[3])
                a[1]=max(.92*a[1],a[0]*p[second])
                a[0]=max(.92*a[0],p[first])
    return path**.25


def scores(q,h,head):
    if h.shape!=(len(q),512) or not np.isfinite(h).all():
        raise ValueError("invalid embeddings")
    return sequence_scores(q),predict(head,h)


def merge(base,t,ranks,floor,guard=30):
    events,added=[],[]
    last=[-100,-100,-100]
    thresholds=np.broadcast_to(floor,(2,))
    proposals={int(i):int(v.argmax())+1 for i,v in zip(t,ranks) if v.max()>=thresholds[v.argmax()]}
    original=dict(base)
    for block in sorted(set(original)|set(proposals)):
        k=original.get(block) or proposals[block]
        if block-last[k]<guard and (block not in original or last[k] in added):
            continue
        events.append([block,k])
        last[k]=block
        if block not in original:
            added.append(block)
    return events


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--engine",choices=("fp","s02"),required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    head=json.loads((a.root/"classifier.json").read_text())["model"]
    report={}
    for f in sorted(a.root.glob(a.engine+"-*.npz")):
        d=np.load(f)
        name=f.stem.split("-",1)[1]
        suite="playback" if name in ("clean","overlap","background") else name
        baseline=json.loads((a.root/f"s02{suite}.json").read_text())["results"][name]
        if baseline["pcm"]!=str(d["pcm"]):
            raise ValueError("PCM mismatch")
        base=baseline["runs"]["gate42"]["events"]
        spans,names=[json.loads(str(d[key])) for key in ("spans","names")]
        seq,word=scores(d["q"],d["h"],head)
        results={}
        events=merge(base,d["t"],np.sqrt(seq*word),(.60,.70))
        r=bench.summary(events,spans,names)
        results["chosen"]=[*r["hits"],r["false_events"],r["wrong_multiple"]]
        print(name,"chosen",results["chosen"],flush=True)
        for kind,ranks in (("word",word),("path",seq),("joint",np.sqrt(seq*word))):
            for level in (.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.9,.95,.99):
                events=merge(base,d["t"],ranks,level)
                r=bench.summary(events,spans,names)
                results[f"{kind}-{level}"]=[*r["hits"],r["false_events"],r["wrong_multiple"]]
        report[name]=results
        print(name,results["joint-0.4"],results["joint-0.5"],flush=True)
    if not report:
        p.error("no traces")
    if not a.dry_run:
        if not a.output:
            p.error("need --output")
        with a.output.open("x") as f:
            json.dump(report,f,allow_nan=False)


if __name__=="__main__":
    main()
