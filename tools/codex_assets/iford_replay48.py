"""Frozen Gate46 comparison of prefix heads, replacement and causal soft paths."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_select46 import r, read, dominates
from tools.codex_assets.iford_fusion43 import sequence_scores


def soft_path(q, decay=.92):
    """Accumulate ordered four-onset paths; saturate accumulated support at one."""
    if (q.ndim != 3 or q.shape[1:] != (10, 5) or not np.isfinite(q).all()
            or (q < 0).any() or (q > 1).any() or not 0 < decay < 1):
        raise ValueError("invalid posterior or decay")
    out = np.zeros((len(q), 2))
    for k, (first, second) in enumerate(((1, 2), (3, 4))):
        a = b = c = 0.
        for i, rows in enumerate(q):
            end = 0.
            for p in rows:
                end += c * p[4]
                c = min(1., decay * c + b * p[3])
                b = min(1., decay * b + a * p[second])
                a = min(1., decay * a + p[first])
            out[i, k] = min(1., end) ** .25
    return out


def parity_check(lib, name, q, scores, baseline, candidate):
    import ctypes
    pointer = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    run = ctypes.CDLL(str(lib.resolve())).replay48
    run.argtypes = [ctypes.c_size_t, pointer, pointer]
    run.restype = None
    result = np.empty(scores.shape, dtype=np.float32)
    run(len(q), np.ascontiguousarray(q, dtype=np.float32), result)
    error = np.max(np.abs(scores-result))
    if error > 1e-5 or not np.array_equal(scores >= .65, result >= np.float32(.65)):
        raise ValueError("C path mismatch " + name)
    removed = set(map(tuple, baseline)) - set(map(tuple, candidate))
    added = set(map(tuple, candidate)) - set(map(tuple, baseline))
    print(name, len(q), "max_error", float(error), "added", sorted(added), "removed", sorted(removed))


def evaluate(root, parity=None):
    base45 = r.ROOT / "build/iford-gate45"
    base46 = r.ROOT / "build/iford-gate46"
    ref = read(base46 / "large.json")["large-45/word/0.999"]
    old = [read(p) for p in (base45 / "control.json", base45 / "continuous/seed2.json",
                              base46 / "large-45.json")]
    models = {f"{kind}-{seed}": read(root / f"{kind}-{seed}.json")
              for kind in ("prefix", "control") for seed in (45, 2346, 3407)}
    if any(m["teacher"] != r.temporal.PIN for m in models.values()):
        raise ValueError("wrong teacher")
    report = {}
    for name, baseline in ref.items():
        with np.load(base45 / (name + ".npz")) as d:
            t, seq, q, h, peaks, word = (d[k] for k in ("t", "seq", "q", "h", "peaks", "word"))
            fixed, rescue = (dict(json.loads(str(d[k]))) for k in ("fixed", "rescue"))
            spans, names = (json.loads(str(d[k])) for k in ("spans", "names"))
        if not np.allclose(seq, sequence_scores(q)) or not np.all(np.diff(t) > 0):
            raise ValueError("alignment drift")
        a, b, c = (r.temporal.predict(m, q, h) for m in old)
        extra = {**r.proposals(t, c, .999), **r.proposals(t, np.sqrt(peaks * a), .70),
                 **r.proposals(t, b, .999), **r.proposals(t, seq, .70), **rescue}
        stream = r.proposals(t, np.sqrt(seq * word), (.60, .70))

        def score(key, adds, main=stream):
            events = r.old.combine(fixed, main, {**adds, **extra})
            report.setdefault(key, {})[name] = r.metrics(events, spans, names)

        score("baseline", {})
        if report["baseline"][name] != baseline:
            raise ValueError("baseline drift " + name)
        paths = {"viterbi": seq, "sum": soft_path(q), "short": soft_path(q, .80)}
        if parity:
            adds = r.proposals(t, paths["sum"], .65)
            parity_check(parity, name, q, paths["sum"], r.old.combine(fixed, stream, extra),
                         r.old.combine(fixed, stream, {**adds, **extra}))
        scores = {k: r.temporal.predict(m, q, h) for k, m in models.items()}
        for kind in ("prefix", "control"):
            scores[kind] = np.mean([v for k, v in scores.items() if k.startswith(kind + "-")], 0)
        for level in (.3, .4, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .98, .99, .995, .999):
            for k, path in paths.items():
                score(f"independent/{k}/{level}", r.proposals(t, path, level))
            for k, values in scores.items():
                score(f"word/{k}/{level}", r.proposals(t, values, level))
                score(f"replace/{k}/{level}", {}, r.proposals(t, np.sqrt(seq * values), level))
                for mode, path in paths.items():
                    score(f"{mode}/{k}/{level}", r.proposals(t, np.sqrt(path * values), level))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--parity", type=Path, help="compiled tests/iford_soft48.c library")
    args = parser.parse_args()
    report = evaluate(args.root, args.parity)
    ref = report["baseline"]
    better = sorted((sum(sum(row[:2]) - sum(ref[n][:2]) for n, row in rows.items()), key)
                    for key, rows in report.items() if rows != ref and
                    all(dominates(row, ref[n]) for n, row in rows.items()))
    print("variants", len(report)-1, "changed without regression", len(better), better[-10:])
    if not args.dry_run:
        with (args.root / "replay.json").open("x") as f:
            json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
