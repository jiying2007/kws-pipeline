"""Export the Gate46 frozen third head, after replay and held-out checks."""
import argparse
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_select46 import read, evaluate, dominates
from tools.codex_assets.iford_teacher46 import DIGEST


def export(root, baseline, dry):
    model = root/"large-45.json"
    net = read(model)
    if net["provenance"]["encoder"]!=DIGEST or net["seed"]!=45 or not net["distill"]:
        raise ValueError("incorrect teacher")
    ref, report = evaluate(baseline,[model])
    rows = report["large-45/word/0.999"]
    if rows==ref or not all(dominates(row,ref[k]) for k,row in rows.items()):
        raise ValueError("no improvement")
    groups = [item for i in range(3) for item in read(root/f"negative{i}.json")]
    if sorted(int(item["group"]) for item in groups)!=list(range(15)):
        raise ValueError("missing negative streams")
    for item in groups:
        v = np.asarray(item["maxima"]["large-45"])
        if v.shape!=(2,) or not np.all((v>=0)&(v<.999)):
            raise ValueError("held-out trigger")
    body = []
    for j,arr in enumerate(net["weights"]):
        data = np.asarray(arr)
        if not np.isfinite(data).all():
            raise ValueError("invalid weights")
        values = ",".join(float(v).hex()+"f" for v in data.flatten())
        body.append(f"static const float t45_2_{j}[]={{"+values+"};")
    print(rows)
    if not dry:
        with (root/"weights46.h").open("x") as f:
            f.write("\n".join(body)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    export(a.root,a.baseline,a.dry_run)
