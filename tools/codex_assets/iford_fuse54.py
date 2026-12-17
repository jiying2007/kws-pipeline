"""Causal three-way agreement on existing scores, without extra model calls."""
import argparse
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_probe54 import BUILD, traces, read, replay, r, pair_scores, soft_path
from tools.codex_assets.iford_eval53 import regressions
from tools.codex_assets.iford_compare49 import conditional


def agreement(w,t,soft,head):
    pairs = pair_scores(w)
    if len(t)!=len(soft) or soft.shape!=head.shape or np.any(t<0) or np.any(np.diff(t)<=0):
        raise ValueError("bad stream")
    peaks = np.stack([pairs[max(0,2*b-31):2*b+1].max(0) for b in t])
    same = (soft.argmax(1)==peaks.argmax(1)) & (soft.argmax(1)==head.argmax(1))
    mask = same[:,None] & (soft>=.10) & (peaks>=.10)
    return np.where(mask,np.cbrt(soft*peaks*head),0.)


def evaluate(path,expected,verify=False):
    with np.load(path) as d:
        w,t,q,h = (d[k] for k in ("w","t","q","h"))
        info = json.loads(str(d["info"]))
        names = info["names"]
    net = read(BUILD/"iford-gate46/large-45.json")
    confidence = agreement(w,t,soft_path(q),r.temporal.predict(net,q,h))
    out = {"base":expected}

    def observe(spans,branches,events):
        def hits(es):
            trials = r.old.bench.r.split(dict(events=[k for _,k in es],
                hit_blocks=[i for i,_ in es],confirm_blocks=[]),spans)
            return {i for i,x in enumerate(trials) if x["label"] and x["events"]==[x["label"]]}
        good = hits(events)
        primary,stream = branches.pop("primary"),branches.pop("stream")
        other = {b:k for branch in branches.values() for b,k in branch.items()}
        if r.old.combine(primary,stream,other)!=events or r.metrics(events,spans,names)!=expected[:6]:
            raise ValueError("49B drift")
        for cutoff in ((.30,.35,.40,.45,.50,.55) if verify else (.45,.50,.55,.60,.65,.70)):
            if verify:
                proposals,_ = conditional(t,confidence,info["requests"],set(info["busy"]),
                                          {int(b):v for b,v in info["scores"].items()},cutoff,.5,False)
            else:
                proposals = r.proposals(t,confidence,cutoff)
            proposal = r.old.combine(primary,stream,{**proposals,**other})
            correct = hits(proposal)
            out[str(cutoff)] = r.metrics(proposal,spans,names)+[len(good-correct),len(correct-good)]
    replay(path,{},None,return_hits=True,observe=observe)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    paths,_ = traces()
    frozen = read(BUILD/"iford-gate53/evaluation.json")
    if args.dry_run:
        return
    rows = {f.stem:evaluate(f,frozen[f.stem]["base"],args.verify) for f in paths}
    for k in list(next(iter(rows.values())))[1:]:
        print(k,[sum(v[k][i]-v["base"][i] for v in rows.values()) for i in range(8)],
              len(regressions(rows,k)))
    with (args.root/("verified.json" if args.verify else "fusion.json")).open("x") as f:
        json.dump(rows,f,allow_nan=False)


if __name__=="__main__":
    main()
