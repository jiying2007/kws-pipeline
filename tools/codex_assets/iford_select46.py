"""Compare aligned temporal heads at fixed Gate45 event budgets."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets import iford_replay45 as r


def read(path):
    return json.loads(path.read_text())


def dominates(row, baseline):
    return (all(a >= b for a, b in zip(row[:2], baseline[:2]))
            and all(a <= b for a, b in zip(row[2:], baseline[2:])))


def evaluate(root, nets, *, replace=False):
    ref = read(root/"selected.json")
    control = read(root/"control.json")
    original = read(root/"continuous/seed2.json")
    models = {f.stem: read(f) for f in nets}
    if any(m["teacher"] != r.temporal.PIN for m in [control, original, *models.values()]):
        raise ValueError("wrong teacher")
    report = {}
    for name, baseline in ref.items():
        with np.load(root/f"{name}.npz") as data:
            base, rescue = [dict(json.loads(str(data[key]))) for key in ("fixed","rescue")]
            spans, names = [json.loads(str(data[key])) for key in ("spans","names")]
            t, seq, q, h, peaks = [data[k] for k in ("t","seq","q","h","peaks")]
            stream = r.proposals(t, np.sqrt(seq*data["word"]), (.60,.70))
            short = r.proposals(t, np.sqrt(peaks*r.temporal.predict(control,q,h)), .70)
            prior = r.proposals(t, r.temporal.predict(original,q,h), .999)
            strong = r.proposals(t, seq, .70)
        def score(extra):
            extra.update(strong)
            extra.update(rescue)
            return r.metrics(r.old.combine(base,stream,extra),spans,names)
        if score({**short, **prior}) != baseline:
            raise ValueError("baseline drift in "+name)
        for key, net in models.items():
            values = r.temporal.predict(net,q,h)
            for kind, scores in (("word",values), ("pair",np.sqrt(values*peaks)),
                                 ("path",np.sqrt(values*seq))):
                for limit in (.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.98,.99,.995,.999):
                    added = r.proposals(t,scores,limit)
                    if replace:
                        row = score({**short, **added})
                    else:
                        row = score({**added, **short, **prior})
                    report.setdefault(f"{key}/{kind}/{limit}",{})[name] = row
    return ref, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--replace",action="store_true",help="replace the continuous head instead of adding one")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if len(set(f.stem for f in a.models)) != len(a.models):
        p.error("unique model names required")
    if not a.output and not a.dry_run:
        p.error("specify --output")
    ref, report = evaluate(a.root,a.models,replace=a.replace)
    valid = [(sum(sum(row[:2])-sum(ref[n][:2]) for n,row in rows.items()),k,rows)
             for k,rows in report.items() if rows != ref and
             all(dominates(row,ref[n]) for n,row in rows.items())]
    print("tested",len(report),"improved",len(valid))
    for gain,k,rows in sorted(valid,reverse=True)[:5]:
        print(gain,k,{n:v for n,v in rows.items() if v!=ref[n]})
    if not a.dry_run:
        with a.output.open("x") as f:
            json.dump(report,f,allow_nan=False)


if __name__ == "__main__":
    main()
