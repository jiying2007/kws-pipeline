"""Recompute every stream-dependent path under a new S02 calibration."""
import argparse
import json
from pathlib import Path

from tools.codex_assets import iford_replay45 as replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", required=True, type=Path)
    p.add_argument("--digest", required=True)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    if replay.sha256((a.traces/"stream.img").read_bytes()).hexdigest()!=a.digest:
        p.error("wrong candidate")
    if a.dry_run:
        return
    replay.prepare(a.traces,traces=a.traces,digest=a.digest)
    result = replay.select(a.traces,True,frozen=a.root)
    with (a.traces/"events.json").open("x") as f:
        json.dump(result,f)


if __name__=="__main__":
    main()
