"""Export only the third temporal head on top of frozen 49B."""
import argparse
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_adapt52 import IMAGE, HEADS, REF, inc, read, dominates


def validate(root):
    model = read(root/"verified/head2-3407.json")
    if (model["image"]!=IMAGE or model["seed"]!=3407 or
            model["parent"]!=inc.sha256(HEADS[2].read_bytes()).hexdigest() or
            model["weights"]!=read(root/"head2-3407.json")["weights"]):
        raise ValueError("unverified model")
    neg = [row for i in range(3) for row in read(root/f"negative{i}.json")]
    expected = {v["group"]:v["pcm"] for i in range(3) for v in read(REF/f"negative{i}.json")}
    scores = np.array([row["maxima"]["head2-3407"] for row in neg])
    if (len(expected)!=15 or {row["group"]:row["pcm"] for row in neg}!=expected
            or scores.shape!=(15,2) or not np.all((scores>=0)&(scores<.999))):
        raise ValueError("held-out regression")
    report = read(root/"legacy.json")
    key = "single2-3407"
    if (len(report)!=36 or not all(dominates(v[key][:7],v["49B"][:7]) for v in report.values())
            or not all(sum(v[key][i]-v["49B"][i] for v in report.values())>0 for i in (0,1))):
        raise ValueError("missing dual-word gains")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    model = validate(a.root)
    shapes = [(136,), (136,), (24,136), (24,), (32,144), (32,), (3,32), (3,)]
    body = []
    for j,arr in enumerate(model["weights"]):
        v = np.array(arr)
        if v.shape!=shapes[j] or not np.isfinite(v).all() or (j==1 and v.min()<=0):
            raise ValueError("invalid array")
        body.append(f"static const float t45_2_{j}[]={{"+",".join(float(x).hex()+"f" for x in v.flatten())+"};")
    if len(body)!=len(shapes):
        raise ValueError("incomplete export")
    if not a.dry_run:
        with (a.root/"weights46.h").open("x") as f:
            f.write("\n".join(body)+"\n")


if __name__=="__main__":
    main()
