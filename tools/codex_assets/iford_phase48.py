"""Stress the independent FSMN path at multiple causal chunk offsets, without retuning."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_incremental43 import Window, LIB, collect, runners
from tools.codex_assets.iford_replay48 import r, soft_path, sequence_scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--suite", choices=("mixed", "repeat", "playback", "speech", "transfer"), required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and not args.output:
        p.error("need output")
    r.torch.set_num_threads(1)
    window = Window(args.package, LIB)
    fp, _ = runners(window, False)
    report = {}
    for name, raw, spans, names in r.old.inputs(args.suite):
        with np.load(r.ROOT / f"build/iford-gate45/{name}.npz") as data:
            if str(data["pcm"]) != r.sha256(raw).hexdigest():
                raise ValueError("PCM drift in " + name)
        if args.dry_run:
            continue
        report[name] = []
        for shift in (0, 2, 4, 6):
            offsets = [(lo + shift, hi + shift, k, ident) for lo, hi, k, ident in spans]
            t, q, _ = map(np.asarray, zip(*collect(window, fp, bytes(shift*1280) + raw)))
            old = r.proposals(t, sequence_scores(q), .70)
            adds = r.proposals(t, soft_path(q), .65)
            row = [r.metrics(r.old.combine({}, old, extra), offsets, names) for extra in ({}, adds)]
            report[name].append(dict(shift_ms=40*shift, original=row[0], augmented=row[1]))
            print(name, shift*40, row, flush=True)
    if not args.dry_run:
        with args.output.open("x") as f:
            json.dump(report, f)


if __name__ == "__main__":
    main()
