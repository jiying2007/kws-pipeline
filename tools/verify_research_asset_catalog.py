#!/usr/bin/env python3
"""Check the catalog's exact payload bytes. Never deserialize a checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

CATALOG = Path(__file__).resolve().parents[1] / "models/registry/research-catalog-20261212.json"
ALLOWED = {".pt", ".f32le", ".r1hq8", ".json", ".pack", ".npz", ".f32", ".bin"}


def verify(catalog, root):
    if catalog.get("schema") != "kws-research-asset-catalog-v1":
        raise ValueError("catalog schema")
    if catalog.get("scope") != "research_only" or catalog.get("production_qualified") is not False:
        raise ValueError("research scope")
    entries = catalog["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty entries")
    ids, paths = set(), set()
    total = 0
    for entry in entries:
        model_id = entry["id"]
        if not isinstance(model_id, str) or not model_id or model_id in ids:
            raise ValueError("duplicate or invalid model id")
        ids.add(model_id)
        assets = entry["assets"]
        if not isinstance(assets, list) or not assets:
            raise ValueError("empty model assets: " + model_id)
        for asset in assets:
            name, size, digest = asset["path"], asset["bytes"], asset["sha256"]
            if not isinstance(name, str) or not re.fullmatch(r"(?:zh-cn|en)/[A-Za-z0-9._/-]+", name):
                raise ValueError("asset path")
            parts = name.split("/")
            if any(part in ("", ".", "..") for part in parts) or name in paths:
                raise ValueError("duplicate or unsafe asset path")
            paths.add(name)
            if Path(name).suffix not in ALLOWED or type(size) is not int or size <= 0:
                raise ValueError("asset format or size: " + name)
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("asset digest: " + name)
            path = root
            for part in parts:
                path = path / part
                if path.is_symlink():
                    raise ValueError("symlink: " + name)
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError("missing or wrong size: " + name)
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError("SHA256 mismatch: " + name)
            total += size
    return {"verified_assets": len(paths), "verified_entries": len(ids), "bytes": total,
            "scope": "byte_integrity_only", "production_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--root", type=Path, default=CATALOG.parent)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(json.loads(args.catalog.read_text(encoding="utf-8")), args.root),
                         sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
