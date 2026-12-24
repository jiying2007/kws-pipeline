#!/usr/bin/env python3
"""Recompute archived feature-space QbyE contrasts; no audio or model execution."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

import numpy as np

from verify import read_json

REGIONS = {"full", "first", "mid", "last", "duration"}
SCHEMA = "kws-qbye-private-replay-v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def normalized(x):
    x = x.astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def window(x, region):
    require(region in REGIONS - {"duration"}, "unknown region")
    return x if region == "full" else np.array_split(x, 3)[("first", "mid", "last").index(region)]


def distance(x, y, region):
    """Frozen minimum-sum path; path length average, deterministic tie order."""
    require(region in REGIONS, "unknown region")
    if region == "duration":
        return abs(math.log(len(x) / len(y)))
    x, y = normalized(window(x, region)), normalized(window(y, region))
    require(len(x) > 0 and len(y) > 0, "empty feature window")
    d = np.maximum(1 - x @ y.T, 0)
    n, m = d.shape
    c = np.full((n + 1, m + 1), np.inf)
    length = np.zeros((n + 1, m + 1), np.int32)
    c[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prev, count = min((c[i-1, j-1], length[i-1, j-1]),
                              (c[i-1, j], length[i-1, j]),
                              (c[i, j-1], length[i, j-1]))
            c[i, j] = prev + d[i-1, j-1]
            length[i, j] = count + 1
    return float(c[-1, -1] / length[-1, -1])


def load_feature(entry, root):
    require(type(entry) is dict and set(entry) == {"id", "path", "sha256"}, "unexpected feature fields")
    name = entry["path"]
    require(isinstance(name, str) and name and "\\" not in name, "invalid feature path")
    rel = PurePosixPath(name)
    require(not rel.is_absolute() and ".." not in rel.parts and str(rel) == name and rel.suffix == ".npy"
            and not re.match(r"^[A-Za-z]:", name), "noncanonical feature path")
    path = root / name
    require(not any((root / PurePosixPath(*rel.parts[:i])).is_symlink()
                    for i in range(1, len(rel.parts)+1)), "symlink feature path")
    require(isinstance(entry["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]),
            "invalid feature hash")
    require(path.is_file() and path.stat().st_size <= 128 * 1024 * 1024, "missing or excessive feature")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == entry["sha256"], "feature hash mismatch")
    x = np.load(io.BytesIO(raw), allow_pickle=False)
    require(type(x) is np.ndarray and x.ndim == 2 and x.dtype.kind == "f" and
            3 <= x.shape[0] <= 2000 and 1 <= x.shape[1] <= 4096 and np.isfinite(x).all(),
            "invalid feature array")
    return x


def run(manifest, root):
    require(type(manifest) is dict and set(manifest) == {"schema", "features", "comparisons"}
            and manifest["schema"] == SCHEMA, "invalid replay manifest")
    entries, comparisons = manifest["features"], manifest["comparisons"]
    require(type(entries) is list and 0 < len(entries) <= 10000 and
            type(comparisons) is list and 0 < len(comparisons) <= 100000, "invalid finite replay roster")
    features, hashes = {}, {}
    for entry in entries:
        ident = entry.get("id") if isinstance(entry, dict) else None
        require(isinstance(ident, str) and ident and ident not in features, "duplicate or invalid feature id")
        features[ident] = load_feature(entry, root)
        hashes[ident] = entry["sha256"]
    require(len({x.shape[1] for x in features.values()}) == 1, "incompatible feature dimensions")
    @lru_cache(maxsize=None)
    def score(a, b, region):
        return distance(features[a], features[b], region)
    out, seen = [], set()
    for row in comparisons:
        require(type(row) is dict and set(row) == {"id", "query", "own", "alternate", "region"},
                "unexpected comparison fields")
        ident, q, own, alt, region = (row[x] for x in ("id", "query", "own", "alternate", "region"))
        require(isinstance(ident, str) and ident and ident not in seen, "duplicate comparison id")
        seen.add(ident)
        require(isinstance(q, str) and isinstance(region, str) and q in features and region in REGIONS and
                type(own) is list and type(alt) is list and 0 < len(own) == len(alt) <= 100 and
                all(isinstance(a, str) and a in features for a in own + alt), "invalid comparison roster")
        require(len(set(own + alt)) == len(own + alt) and q not in own + alt,
                "self-reference or duplicate comparison reference")
        # Multiple IDs pointing at the same source bytes are not independent references.
        require(len({hashes[a] for a in [q]+own+alt}) == 1+len(own)+len(alt),
                "feature-byte collision in comparison")
        a = [score(q, r, region) for r in own]
        b = [score(q, r, region) for r in alt]
        margin = float(np.mean(b)-np.mean(a))
        out.append({"id": ident, "own": a, "alternate": b, "margin": margin,
                    "intended_closer": margin > 0})
    return {"schema": "kws-qbye-replay-result-v1", "rows": out,
            "unique_comparisons": score.cache_info().misses,
            "scope": "cached feature arithmetic only; not independent labels or model inference"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="owner-private result; never commit this file")
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists() and not args.output.is_symlink(), "output must be new")
        result = run(read_json(args.manifest), args.root.resolve())
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps({"rows": len(result["rows"]), "unique_comparisons": result["unique_comparisons"],
                          "scope": result["scope"]}))
    except (ValueError, OSError, TypeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
