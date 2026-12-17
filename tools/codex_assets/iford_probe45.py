"""Check Gate45 synthetic board features, posteriors and both temporal heads."""
import argparse
import json
from pathlib import Path

import numpy as np
from tools.codex_assets.iford_probe43 import compare


def check(root, package, l5, board, dry_run=False):
    blob = board.read_bytes()
    if len(blob) != 16 * 4058 * 4:
        raise ValueError("expected two Gate45 probes")
    b = np.frombuffer(blob, dtype="<f4").reshape(2, 8, 4058)
    if not np.isfinite(b).all():
        raise ValueError("non-finite probe")
    results = compare(l5, b[:, :, :4054].copy().tobytes())
    for row in results:
        print(row["word"], row["metrics"])
    if dry_run:
        return
    from tools.codex_assets import iford_temporal45 as tp
    window = tp.inc.Window(package, tp.inc.LIB)
    _, sim = tp.inc.runners(window, True, image=l5/"stream.img", digest=tp.inc.L5_DIGEST)
    models = [json.loads((root/f).read_text()) for f in ("control.json", "continuous/seed2.json")]
    for i, row in enumerate(b):
        with np.load(l5/f"probe{i+1}.npz") as data:
            x = data["features"]
        h = np.stack([a[2] for a in tp.inc.stream(sim, x)])
        q = row[:, 4000:4050].reshape(8, 10, 5)
        expected = np.column_stack([tp.predict(model, q, h) for model in models])
        print(i+1, "temporal peak", abs(row[:, 4054:]-expected).max())
        np.testing.assert_allclose(row[:, 4054:], expected, atol=2e-4, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "package", "l5", "board"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="check layout and cached references only")
    check(**vars(parser.parse_args()))
