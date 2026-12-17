"""Learn a repeat-only support score from training FSMN outputs, keeping the hard floor."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_veto56 import windows


def fit(x,labels):
    if x.shape!=(len(labels),4) or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError("invalid scores")
    pos = labels==2
    if not pos.any() or pos.all():
        raise ValueError("missing class")
    # Fit a regularised linear logit with class balancing. Use hard matches for
    # the decision boundary, including the most confusing non-target window.
    hard = (x[:,1]>=.5)&(x[:,1]>x[:,0])
    a = np.column_stack((x,np.ones(len(x))))
    coef = np.zeros(5)
    weight = np.where(pos,.5/pos.sum(),.5/(~pos).sum())*(1+3*hard)
    penalty = np.diag([.001]*4+[1e-6])
    for _ in range(24):
        p = 1/(1+np.exp(-np.clip(a@coef,-40,40)))
        grad = a.T@(weight*(p-pos))+penalty@coef
        curvature = (a.T*(weight*p*(1-p)))@a+penalty
        coef -= np.linalg.solve(curvature,grad)
    score = a@coef
    coef[4] -= max(0.,score[hard&~pos].max(initial=-np.inf)+.01)
    coef = coef.astype(np.float32)
    accept = hard&((a@coef)>=0)
    if not np.isfinite(coef).all() or (accept&~pos).any():
        raise ValueError("unsafe training calibration")
    return coef,dict(positive=int(pos.sum()),hard_positive=int((pos&hard).sum()),
                     hard_negative=int((~pos&hard).sum()),accepted=int(accept.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    rows = sorted(r for i in range(4) for r in json.loads((args.root/f"veto-{i}.json").read_text()))
    if len(rows)!=1492 or [r[:3] for r in rows]!=[
            [i,k,sha256(raw).hexdigest()] for i,(k,raw) in enumerate(windows(args.root))]:
        raise ValueError("invalid training source")
    coef,stats = fit(np.array([r[3]+r[4] for r in rows]),np.array([r[1] for r in rows]))
    print(stats,coef)
    if args.dry_run:
        return
    with (args.root/"scan56_weights.h").open("x") as f:
        f.write("#pragma once\nstatic const float support56[5]={"+
                ",".join(float(v).hex()+"f" for v in coef)+"};\n")
    with (args.root/"calibration.json").open("x") as f:
        json.dump(dict(weights=coef.tolist(),training=stats),f,allow_nan=False)


if __name__=="__main__":
    main()
