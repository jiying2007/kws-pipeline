"""Re-evaluate frozen Gate42 events and competing causal FSMN overlays."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_fusion43 import bench, merge, predict, sequence_scores
from tools.codex_assets.iford_incremental43 import L5_DIGEST


def accumulated(q):
    """Bounded accumulation over ordered paths. Never consume one frame twice."""
    if q.ndim != 3 or q.shape[1:] != (10, 5) or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("bad posterior")
    out = np.zeros((len(q), 2))
    for k, ids in enumerate(((1, 2, 3, 4), (3, 4, 3, 4))):
        state = [1., 0., 0., 0.]
        for i, chunk in enumerate(q):
            total = 0.
            for p in chunk:
                total += (1-total)*state[3]*p[4]
                for j in (3, 2, 1):
                    carry = .92*state[j]
                    state[j] = carry+(1-carry)*state[j-1]*p[ids[j-1]]
            out[i, k] = total**.25
    return out


def alternatives(q, h, old, new):
    path = sequence_scores(q)
    agg = accumulated(q)
    first, second = predict(old, h), predict(new, h)
    for name, cls in (("original", first), ("augmented", second),
                      ("ensemble", np.maximum(first, second))):
        yield name, np.sqrt(path*cls)
        yield name+"-sum", np.sqrt(agg*cls)
        # Causal 300 ms tolerance for the timing of the classifier peak.
        prev = np.vstack((np.zeros(2), cls[:-1]))
        yield name+"-early", np.sqrt(agg*np.maximum(cls, .85*prev))
        delay = np.vstack((np.zeros(2), agg[:-1]))
        yield name+"-late", np.sqrt(np.maximum(agg, .85*delay)*cls)


def evaluate(root, traces, classifier, l5):
    old, new = [json.loads(f.read_text())["model"] for f in (root/"classifier.json", classifier)]
    report = {}
    for name in ("repeat", "speech", "mixed", "transfer", "clean", "overlap", "background"):
        suite = "playback" if name in ("clean", "overlap", "background") else name
        base = json.loads((root/f"s02{suite}.json").read_text())["results"][name]
        d = np.load(traces/f"s02-{name}.npz")
        if str(d["pcm"]) != base["pcm"] or (l5 and str(d["engine"]) != L5_DIGEST):
            raise ValueError("mismatched trace")
        spans, names = [json.loads(str(d[key])) for key in ("spans", "names")]
        for kind, scores in alternatives(d["q"], d["h"], old, new):
            for floor in ((.60, .70), (.55, .65), (.60, .65), (.65, .70), (.65, .75), (.70, .75)):
                events = merge(base["runs"]["gate42"]["events"], d["t"], scores, floor)
                r = bench.summary(events, spans, names)
                key = f"{kind}-{floor[0]:.2f}-{floor[1]:.2f}"
                report.setdefault(key, {})[name] = [*r["hits"], r["false_events"], r["wrong_multiple"]]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "traces", "classifier"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--l5", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    report = evaluate(a.root, a.traces, a.classifier, a.l5)
    if not a.dry_run:
        if not a.output:
            p.error("need --output")
        with a.output.open("x") as f:
            json.dump(report, f, allow_nan=False)
    for key, suites in report.items():
        if key.endswith("-0.60-0.70"):
            print(key, *suites.values())


if __name__ == "__main__":
    main()
