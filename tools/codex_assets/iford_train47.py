"""Retrain both words with partial temporal masking and per-word hard positives."""
import argparse
from pathlib import Path
from hashlib import sha256
from tools.codex_assets import iford_temporal45 as tp
from tools.codex_assets.iford_teacher46 import DIGEST


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch = tp.torch
    torch.set_num_threads(1)
    src = tp.inc.ROOT/"build/iford-gate46"
    parts = []
    for name in ("large","weak","s02"):
        data = torch.load(src/(name+".pt"),map_location="cpu",weights_only=True)
        if not all(len(x)==len(data[0]) for x in data):
            raise ValueError("bad aligned targets")
        # Different encoders have different coordinates. Only the large
        # teacher supplies auxiliary labels in this joint experiment.
        if name!="large":
            data[-1].zero_()
        parts.append(data)
    if a.dry_run:
        return
    path = a.root/"joint.pt"
    with path.open("xb") as f:
        torch.save(tuple(torch.cat(z) for z in zip(*parts)),f)
    info = dict(encoder=DIGEST,weak_context=True,data=sha256(path.read_bytes()).hexdigest())
    for seed in (45,2346,3407):
        tp.train(path,seed,True,a.root/f"joint-{seed}.json",provenance=info,weak_context=True)
        print(seed,flush=True)


if __name__=="__main__":
    main()
