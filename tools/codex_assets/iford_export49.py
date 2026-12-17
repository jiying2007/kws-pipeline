"""Export the fourth temporal head for isolated Gate49 experiments."""
import argparse
from pathlib import Path

import numpy as np

from tools.codex_assets.iford_capture49 import read
from tools.codex_assets.iford_teacher46 import DIGEST
from tools.codex_assets.iford_temporal45 import PIN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--word", type=float, choices=(.99,.995,.999), default=.99)
    p.add_argument("--path", type=float, choices=(.55,.6,.65), default=.55)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    key = "expanded-45"
    model = read(a.root / (key + ".json"))
    if (model["seed"] != 45 or model["teacher"] != PIN or model["encoder"] != DIGEST or
        model["inputs"]["confusable119"] != "c07e20ed42cec67f9f8e38b4c037294679be0766b15e619ac1593284b78af5d1"):
        raise ValueError("wrong model")
    groups = [row for i in range(3) for row in read(a.root/f"negative{i}.json")]
    if sorted(int(g["group"]) for g in groups) != list(range(15)):
        raise ValueError("incomplete holdout")
    maxima = np.asarray([g["maxima"][key] for g in groups])
    if maxima.shape != (15,2) or not np.all((maxima>=0) & (maxima<a.word)):
        raise ValueError("held-out activation")
    shapes = [(136,), (136,), (24,136), (24,), (32,144), (32,), (3,32), (3,)]
    body = []
    for i, arr in enumerate(model["weights"]):
        v = np.asarray(arr)
        if v.shape != shapes[i] or not np.isfinite(v).all():
            raise ValueError("invalid weights")
        body.append("static const float t45_3_%d[]={%s};" %
                    (i, ",".join(float(x).hex()+"f" for x in v.flatten())))
    if len(body) != len(shapes):
        raise ValueError("incomplete weights")
    if not a.dry_run:
        with (a.out/"weights49.h").open("x") as f:
            f.write("\n".join(body)+"\n")
        with (a.out/"config49.h").open("x") as f:
            f.write(f'#define PATH49_MIN {a.path}f\n#define WORD49_MIN {a.word}f\n')
            f.write(f'#define PROFILE49 "confirm={a.path} support=0.50 word={a.word}"\n')


if __name__ == "__main__":
    main()
