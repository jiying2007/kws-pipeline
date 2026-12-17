"""Compare live-cache drift and single-step drift with identical float inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tools.codex_assets import iford_incremental43 as inc


def measure(fp, run, samples):
    errors, local, layers, changes = [], [], [], 0
    for x in samples:
        ref = [np.zeros(inc.s02.CACHE, np.float32) for _ in range(4)]
        live = [s.copy() for s in ref]
        for i in range(0, len(x), 10):
            n = min(10, len(x)-i)
            v = np.zeros((1, 1, 10, 400), np.float32)
            v[0, 0, :n] = x[i:i+n]
            one = run(v, ref)
            y, *ref = fp(v, ref)
            z, *live = run(v, live)
            p, q, r = [inc.posterior(a[0, 0, :n]) for a in (y, z, one[0])]
            errors.extend(abs(p-q))
            local.extend(abs(p-r))
            layers.append([float(np.mean(abs(a-b))) for a, b in zip(ref, live)])
            changes += int((y[0,0,:n].argmax(1) != z[0,0,:n].argmax(1)).sum())
    if not errors:
        raise ValueError("empty corpus")
    diff = np.asarray(errors)
    return dict(frames=len(diff), changed=changes, peak=float(diff.max()),
                above_01=int((diff.max(1)>.1).sum()), mean=float(diff.mean()),
                float_cache_mean=float(np.mean(local)), state_mae=np.mean(layers, axis=0).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--digest", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if sha256(a.image.read_bytes()).hexdigest() != a.digest:
        p.error("wrong candidate")
    w = inc.Window(a.package, inc.LIB)
    fp, sim = inc.runners(w, True, image=a.image.resolve(), digest=a.digest)
    if a.dry_run:
        return
    if not a.output:
        p.error("need --output")
    groups, _ = inc.heads.npu_pair.corpus(inc.ROOT/"build/data-publish/kws-data-20260930")
    samples = [inc.s02.stream.features(w, raw+bytes(23040+(-len(raw))%1280))
               for _, _, raw, _, _ in groups["development_a"]+groups["development_b"]]
    probes = [np.load(inc.ROOT/f"build/iford-gate43/probe{k}.npz")["features"] for k in (1,2)]
    report = dict(image=a.digest, dev=measure(fp, sim, samples), probes=measure(fp, sim, probes))
    with a.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print(report)


if __name__ == "__main__":
    main()
