"""Separate floating to S02 drift from simulator to board drift on frozen inputs."""
import argparse
import json
import numpy as np
from pathlib import Path
from tools.codex_assets.iford_capture49 import BUILD, inc, read, r, soft_path
from tools.codex_assets.iford_probe43 import compare


def evaluate(root):
    l5 = r.L5 / "L5"
    board = compare(l5, (l5/"board.bin").read_bytes())
    probes = []
    for row in board:
        values = {k: float(soft_path(np.asarray(row[k]).reshape(-1,10,5))[:,row["word"]-1].max())
                  for k in ("fp","onnx","s02","board")}
        probes.append(dict(word=row["word"], metrics=row["metrics"], peaks=values))
    suites = {}
    model = read(root/"expanded-45.json")
    for name in ("mixed","repeat","speech","transfer","clean","overlap","background"):
        with np.load(r.BASE/f"fp-{name}.npz") as fp, np.load(l5/f"s02-{name}.npz") as sim:
            if (str(sim["engine"])!=inc.L5_DIGEST or str(sim["pcm"])!=str(fp["pcm"])
                    or not np.array_equal(sim["t"],fp["t"])):
                raise ValueError("unaligned inputs")
            delta = abs(sim["q"]-fp["q"]).reshape(-1,5)
            item = dict(frames=len(delta), mae=float(delta.mean()), peak=float(delta.max()),
                        frames_over_01=int((delta.max(1)>.1).sum()))
            for stage, floor in (("path",.55),("word",.995)):
                left, right = [(soft_path(d["q"]) if stage=="path" else
                               r.temporal.predict(model,d["q"],d["h"])) >= floor for d in (fp,sim)]
                item[stage] = dict(both=int((left & right).sum()), fp_only=int((left & ~right).sum()),
                                   s02_only=int((right & ~left).sum()))
            suites[name] = item
    return dict(probes=probes, suites=suites)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    data = evaluate(args.root)
    suites = list(data["suites"].values())
    for key in ("frames","frames_over_01"):
        print(key,sum(x[key] for x in suites))
    for branch in ("path","word"):
        print(branch,{k:sum(x[branch][k] for x in suites) for k in suites[0][branch]})
    if not args.dry_run:
        with (args.root/"quant.json").open("x") as f:
            json.dump(data,f,allow_nan=False)


if __name__ == "__main__":
    main()
