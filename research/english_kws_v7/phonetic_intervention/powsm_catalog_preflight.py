#!/usr/bin/env python3
"""Validate one pinned public Hub catalog, without downloading model assets."""
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request


def main():
    destination = Path(sys.argv[1])
    destination.mkdir(parents=True, exist_ok=False)
    lock_path = Path(__file__).with_name("powsm-assets.json")
    lock = json.loads(lock_path.read_text())
    task_id = "KWS-R1-POWSM-CATALOG-PREFLIGHT-20261215"
    started = time.time()
    (destination / "started.json").write_text(json.dumps({
        "task_id": task_id, "started_unix": started,
        "lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "asset_downloads": 0, "model_initializations": 0, "acoustic_forwards": 0,
    }, indent=2) + "\n")
    result = {"task_id": task_id, "status": "FAILED", "asset_downloads": 0,
              "model_initializations": 0, "acoustic_forwards": 0}
    try:
        revision = "e51d1a0ac0ebcfec6b6e79f8924ee8c1bc4f572f"
        if lock["revision"] != revision or lock["repo_id"] != "espnet/powsm_ctc":
            raise ValueError("Unexpected model identity")
        url = f"https://huggingface.co/api/models/espnet/powsm_ctc/revision/{revision}?blobs=true"
        with urllib.request.urlopen(url, timeout=45) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("Catalog too large")
        catalog = json.loads(raw)
        if catalog.get("sha") != revision:
            raise ValueError("Catalog revision mismatch")
        verified = []
        for expected in lock["assets"]:
            found = [row for row in catalog["siblings"] if row.get("rfilename") == expected["path"]]
            if len(found) != 1:
                raise ValueError("Missing or duplicate catalog entry")
            row = found[0]
            size = row.get("size")
            if type(size) is not int or not 0 < size <= expected.get("max_bytes", expected.get("bytes", 0)):
                raise ValueError("Catalog byte limit mismatch")
            lfs = row.get("lfs") or {}
            sha = lfs.get("sha256") or lfs.get("oid")
            if expected.get("sha256") and (sha != expected["sha256"] or size != expected["bytes"]):
                raise ValueError("Pinned weight identity mismatch")
            verified.append({"role": expected["role"], "path": expected["path"],
                             "bytes": size, "git_blob_sha1": row.get("blobId"), "lfs_sha256": sha})
        (destination / "catalog.json").write_bytes(raw)
        result.update(status="PINNED_CATALOG_VERIFIED_NO_ASSET_DOWNLOAD",
                      catalog_sha256=hashlib.sha256(raw).hexdigest(), entries=verified)
    except Exception as error:
        result["error_type"] = type(error).__name__
    finally:
        result["elapsed_seconds"] = time.time() - started
        (destination / "returned.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PINNED_CATALOG_VERIFIED_NO_ASSET_DOWNLOAD" else 1


if __name__ == "__main__":
    raise SystemExit(main())
