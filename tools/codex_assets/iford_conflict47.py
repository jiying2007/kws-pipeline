"""Replay disagreement between the greeting sequence and the repeat word head."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.codex_assets.iford_eval47 import dominates, r, read


def evaluate():
    root = r.ROOT / "build/iford-gate45"
    prev = r.ROOT / "build/iford-gate46"
    ref = read(prev / "large.json")["large-45/word/0.999"]
    heads = [read(f) for f in (root / "control.json", root / "continuous/seed2.json",
                               prev / "large-45.json")]
    results = {}
    for name, expected in ref.items():
        with np.load(root / f"{name}.npz") as d:
            t, seq, word, peaks = (d[k] for k in ("t", "seq", "word", "peaks"))
            base, rescue = (dict(json.loads(str(d[k]))) for k in ("fixed", "rescue"))
            spans, names = (json.loads(str(d[k])) for k in ("spans", "names"))
            a, b, c = [r.temporal.predict(m, d["q"], d["h"]) for m in heads]
        stream = r.proposals(t, np.sqrt(seq * word), (.60, .70))
        extra = {**r.proposals(t, c, .999), **r.proposals(t, np.sqrt(peaks * a), .70),
                 **r.proposals(t, b, .999), **r.proposals(t, seq, .70), **rescue}

        def score(key, adds):
            events = r.old.combine(base, stream, {**adds, **extra})
            results.setdefault(key, {})[name] = r.metrics(events, spans, names)

        score("base", {})
        if results["base"][name] != expected:
            raise ValueError(f"baseline drift in {name}")
        for floor in (.12, .20, .25, .30, .35, .40, .50, .60):
            for support in (0., .80, .90, .95):
                for margin in (1, 4, 10):
                    mask = ((seq[:, 0] >= floor) & (seq[:, 0] > margin * seq[:, 1])
                            & (word[:, 1] >= support))
                    score(f"{floor}/{support}/{margin}", {int(i): 1 for i in t[mask]})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    results = evaluate()
    ref = results["base"]
    better = [key for key, rows in results.items() if rows != ref and
              all(dominates(row, ref[name]) for name, row in rows.items())]
    print("variants", len(results) - 1, "nonregressing changes", better)
    for key in ("base", "0.12/0.8/4", "0.3/0.9/4", "0.2/0.0/4"):
        print(key, {n: row[:4] for n, row in results[key].items()})
    if args.output:
        with args.output.open("x") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main()
