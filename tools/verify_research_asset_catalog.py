#!/usr/bin/env python3
"""Verify exact research assets, including lossless split Git payloads; no model loading."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

CATALOG = Path(__file__).resolve().parents[1] / "models/registry/research-catalog-20261212.json"
ALLOWED = {".pt", ".f32le", ".r1hq8", ".json", ".pack", ".npz", ".f32", ".bin"}
MAX_ENTRY_BYTES = 16_000_000


def checked_path(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"(?:zh-cn|en)/[A-Za-z0-9._/-]+", name):
        raise ValueError("asset path")
    path = root
    for part in name.split("/"):
        if part in ("", ".", ".."):
            raise ValueError("unsafe path: " + name)
        path = path / part
        if path.is_symlink():
            raise ValueError("symlink: " + name)
    return path


def check_bytes(root, row, aggregate=None):
    name, size, digest = row["path"], row["bytes"], row["sha256"]
    path = checked_path(root, name)
    if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid size/digest: " + name)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("missing or wrong size: " + name)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
            if aggregate is not None:
                aggregate.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("SHA256 mismatch: " + name)
    return size


def verify(catalog, root, require_mirror=False):
    if catalog.get("schema") != "kws-research-asset-catalog-v1":
        raise ValueError("catalog schema")
    if catalog.get("scope") != "research_only" or catalog.get("production_qualified") is not False:
        raise ValueError("research scope")
    entries = catalog["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty entries")
    ids, logical, physical = set(), set(), set()
    total = 0
    for entry in entries:
        model_id = entry["id"]
        if not isinstance(model_id, str) or not model_id or model_id in ids:
            raise ValueError("duplicate or invalid model id")
        ids.add(model_id)
        assets = entry["assets"]
        if not isinstance(assets, list) or not assets:
            raise ValueError("empty model assets: " + model_id)
        entry_bytes = 0
        for asset in assets:
            name, size, digest = asset["path"], asset["bytes"], asset["sha256"]
            path = checked_path(root, name)
            if name in logical or Path(name).suffix not in ALLOWED:
                raise ValueError("duplicate or unsupported asset: " + name)
            if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid logical asset: " + name)
            logical.add(name)
            storage = asset.get("storage", "git_direct")
            if storage == "git_split":
                parts = asset["parts"]
                if not isinstance(parts, list) or len(parts) < 2:
                    raise ValueError("missing split layout")
                for i, part in enumerate(parts):
                    if part["path"] != name + ".part-%03d" % i:
                        raise ValueError("invalid split order")
                    checked_path(root, part["path"])
                    if type(part["bytes"]) is not int or part["bytes"] <= 0 or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"]):
                        raise ValueError("invalid part metadata")
                if sum(part["bytes"] for part in parts) != size:
                    raise ValueError("split length mismatch")
                if require_mirror or any(checked_path(root, part["path"]).exists() for part in parts):
                    aggregate = hashlib.sha256()
                    for part in parts:
                        if part["path"] in physical:
                            raise ValueError("duplicate part")
                        physical.add(part["path"])
                        check_bytes(root, part, aggregate)
                    if aggregate.hexdigest() != digest:
                        raise ValueError("joined SHA256 mismatch: " + name)
                    if path.exists():
                        check_bytes(root, asset)
                else:
                    if name in physical:
                        raise ValueError("duplicate payload")
                    physical.add(name)
                    check_bytes(root, asset)
            elif storage == "git_direct":
                if name in physical:
                    raise ValueError("duplicate payload")
                physical.add(name)
                check_bytes(root, asset)
            else:
                raise ValueError("unsupported storage")
            entry_bytes += size
        if entry_bytes > MAX_ENTRY_BYTES:
            raise ValueError("research entry exceeds 16 MB")
        if require_mirror:
            for notice in entry.get("notices", []):
                check_bytes(root, notice)
        total += entry_bytes
    return {"verified_assets": len(logical), "verified_entries": len(ids),
            "physical_payloads": len(physical), "bytes": total,
            "scope": "byte_integrity_only", "production_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--root", type=Path, default=CATALOG.parent)
    parser.add_argument("--require-mirror", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(json.loads(args.catalog.read_text(encoding="utf-8")), args.root, args.require_mirror), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
