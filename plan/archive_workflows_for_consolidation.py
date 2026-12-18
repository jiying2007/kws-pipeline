#!/usr/bin/env python3
"""Archive inactive workflows and register the 10-workflow active set."""
from __future__ import annotations

import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
ARCHIVE = ROOT / "research" / "consolidation" / "archive" / "workflows" / "20261217"
MANIFEST = ROOT / "research" / "consolidation" / "source-retention-2026-10-07.json"

KEEP = (
    "ci.yml",
    "dataset-driven-iteration.yml",
    "model-training.yml",
    "model-training-preflight.yml",
    "product-development-experiment.yml",
    "product-training-data-contract.yml",
    "far-nightly.yml",
    "kws-landing-status.yml",
    "repository-cleanup.yml",
    "training-integration.yml",
)


def identity(path: pathlib.Path, data: bytes) -> dict:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "mode": "100644",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": hashlib.sha1(
            b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest(),
    }


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    active_rows = []
    archived: dict[str, dict] = {}
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for target in ARCHIVE.glob("*.txt"):
        archived[target.name] = identity(target, target.read_bytes())
    for workflow in sorted(WORKFLOWS.glob("*.yml")):
        data = workflow.read_bytes()
        if workflow.name in KEEP:
            active_rows.append(identity(workflow, data))
            continue
        target = ARCHIVE / (workflow.name + ".txt")
        if not target.exists():
            target.write_bytes(data)
        archived[target.name] = identity(target, target.read_bytes())
        workflow.unlink()
    archived_rows = [archived[name] for name in sorted(archived)]
    if len(active_rows) != len(KEEP):
        raise SystemExit(f"expected {len(KEEP)} active workflows, got {len(active_rows)}")
    manifest["workflow_consolidation"] = {
        "schema": "workflow-consolidation-v1",
        "date": "2026-12-18",
        "active_workflows": active_rows,
        "archived_workflows": archived_rows,
    }
    with MANIFEST.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"active={len(active_rows)} archived={len(archived_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
