"""Train aligned continuous heads with floating or actual S02 embeddings."""
import argparse
from pathlib import Path

from tools.codex_assets import iford_temporal45 as temporal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--mode", choices=("fp","weak","s02","mixed","large"), required=True)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    torch = temporal.torch
    torch.set_num_threads(1)
    image = temporal.inc.ROOT/"build/iford-gate44/L5/stream.img"
    data = a.root/(a.mode+".pt")
    if a.dry_run:
        temporal.prepare(a.package,data,True)
        if a.mode in ("s02","mixed") and temporal.sha256(image.read_bytes()).hexdigest()!=temporal.inc.L5_DIGEST:
            p.error("wrong L5")
        return
    if not a.reuse:
        if a.mode == "mixed":
            # Only training views, never evaluate on the S02 calibration examples.
            parts = [torch.load(a.root/(k+".pt"), map_location="cpu", weights_only=True)
                     for k in ("fp","weak","s02")]
            with data.open("xb") as f:
                torch.save(tuple(torch.cat((x,y,z,z)) for x,y,z in zip(*parts)),f)
        else:
            quant = a.mode == "s02"
            temporal.prepare(a.package,data,False,True,aligned=True,weak=a.mode=="weak",
                             l5=image if quant else None,views_per_row=2 if quant else 8,
                             hidden_teacher=a.root/"large-teacher.pt" if a.mode=="large" else None)
    from tools.codex_assets.iford_teacher46 import DIGEST
    info = dict(mode=a.mode, data=temporal.sha256(data.read_bytes()).hexdigest(),
                encoder=DIGEST if a.mode=="large" else temporal.teacher.ENCODER)
    for seed,mask in ((45,0.),(2346,0.),(3407,0.),(461,.35),(462,.65)):
        temporal.train(data,seed,True,a.root/f"{a.mode}-{seed}.json",mask,provenance=info)
        print(seed,flush=True)


if __name__ == "__main__":
    main()
