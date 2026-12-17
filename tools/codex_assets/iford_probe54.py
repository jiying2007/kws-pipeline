"""Measure pre-merge evidence at each frozen trial, without changing callbacks."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_replay50 import BUILD, REF, replay, read, soft_path, r
from tools.codex_assets.iford_fusion43 import sequence_scores
from tools.codex_assets.iford_eval53 import attribute


def traces():
    paths = sorted(REF.glob("*.npz"))+[REF/"hold/transfer-3.npz"]
    paths += sorted((BUILD/"iford-gate50").glob("*-1.npz"))
    for stage in (52,53):
        paths += sorted((BUILD/f"iford-gate{stage}/hold").glob("*.npz"))
    expected = read(BUILD/"iford-gate53/branches.json")
    if len(paths)!=45 or {p.stem for p in paths}!=set(expected):
        raise ValueError("trace drift")
    return paths,expected


def pair_scores(w):
    if w.ndim!=2 or w.shape[1]!=3 or not np.isfinite(w).all():
        raise ValueError("bad word scores")
    return np.minimum(w[:-1,1:],w[1:,1:])


def peak(times, values, lo, hi):
    return float(values[(times>=lo)&(times<hi)].max(initial=0.))


def inspect(path,expected):
    result = []
    with np.load(path) as f:
        w,t,q,h = (f[k] for k in ("w","t","q","h"))
    seq,soft = sequence_scores(q),soft_path(q)
    head = r.temporal.predict(read(BUILD/"iford-gate46/large-45.json"),q,h)
    pairs = pair_scores(w)
    blocks = np.arange(1,len(w))//2

    def observe(spans,branches,events):
        if attribute(spans,branches,events)!=expected:
            raise ValueError("proposal drift")
        for i,(lo,hi,k,_) in enumerate(spans):
            if not k or any(any(lo<=b<hi and v==k for b,v in branch.items())
                            for branch in branches.values()):
                continue
            scores = [peak(clock,values[:,k-1],lo,hi) for clock,values in
                      ((blocks,pairs),(t,seq),(t,soft),(t,head))]
            result.append(dict(trial=i,word=k,peaks=scores))
    replay(path,{},None,return_hits=True,observe=observe)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    paths,expected = traces()
    if args.dry_run:
        return
    rows = {f.stem:inspect(f,expected[f.stem]) for f in paths}
    for word,n in enumerate((81,177),1):
        x = np.asarray([v["peaks"] for group in rows.values() for v in group if v["word"]==word])
        if x.shape!=(n,4) or not np.isfinite(x).all():
            raise ValueError("missing trials")
        print(word,"median",np.median(x,axis=0),"above", (x>=[.5,.7,.55,.999]).sum(0),
              "both low",int(((x[:,0]<.1)&(x[:,2]<.1)).sum()))
    with (args.root/"probe.json").open("x") as out:
        json.dump(rows,out,allow_nan=False)


if __name__=="__main__":
    main()
