"""Fit the 56 scan head on more independently timed training windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_calibrate56 import windows,fit
from tools.codex_assets.iford_feedback56 import training
from tools.codex_assets.iford_train55 import BUILD


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    base = BUILD/"iford-gate56"
    records = {}
    corpus = training()  # Initialise synchronous synthesis once per process.
    for ext,root,count in [(False,base,1492),(True,args.root,1918)]:
        rows = sorted(r for i in range(4) for r in json.loads((root/f"veto-{i}.json").read_text()))
        if len(rows)!=count or [v[:3] for v in rows]!=[
                [i,k,sha256(raw).hexdigest()] for i,(k,raw) in enumerate(windows(base,extension=ext,corpus=corpus))]:
            raise ValueError("window drift")
        for _,label,key,hard,soft in rows:
            value = (label,hard+soft)
            if records.setdefault(key,value)!=value:
                raise ValueError("inconsistent supervision")
    x = np.array([v[1] for v in records.values()])
    labels = np.array([v[0] for v in records.values()])
    coef,stats = fit(x,labels)
    print(len(records),stats,coef)
    if args.dry_run:
        return
    with (args.root/"scan56_weights.h").open("x") as f:
        f.write("#pragma once\nstatic const float support56[5]={"+
                ",".join(float(v).hex()+"f" for v in coef)+"};\n")
    with (args.root/"calibration.json").open("x") as f:
        json.dump(dict(weights=coef.tolist(),training=stats,windows=len(records)),f,allow_nan=False)


if __name__=="__main__":
    main()
