#!/usr/bin/env python3
"""Inventory the HI-MIA-CW raw negative bundle on 41; check contamination."""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import tarfile

ROOT = pathlib.Path("/vsdata/leiwenjun/work/audio_process/kws-pipeline")
BUNDLE = ROOT / "build/himia-hardneg-20260928/source-bundles/himia-cw-data.tgz"
HOLDOUT = ROOT / "build/himia-hardneg-20260928/holdout-references.jsonl"
PROV = ROOT / "build/himia-hardneg-20260928/reweighted600.kwm.provenance.json"

SPEAKER = re.compile(r"/([0-9]{4})_[MF][0-9]{2}_")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    members = []
    speakers = collections.Counter()
    speeds = collections.Counter()
    total_bytes = 0
    with tarfile.open(BUNDLE, "r:gz") as tar:
        for info in tar:
            if not info.isfile() or not info.name.endswith(".wav"):
                continue
            members.append(info.name)
            total_bytes += info.size
            match = SPEAKER.search(info.name)
            if match:
                speakers[match.group(1)] += 1
            for speed in ("fast", "normal", "slow"):
                if f"_{speed}_" in info.name:
                    speeds[speed] += 1
                    break

    holdout = []
    with HOLDOUT.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                holdout.append(json.loads(line))
    holdout_recordings = {row["recording"] for row in holdout}
    bundle_recordings = {pathlib.Path(name).stem for name in members}
    provenance = json.loads(PROV.read_text(encoding="utf-8"))
    training = provenance.get("training") or {}
    corpus = training.get("corpus_identity") or {}
    train_recordings = {row.get("recording") for row in corpus.get("recordings", [])}

    report = {
        "schema": "kws-himia-negative-inventory-v1",
        "bundle": {
            "path": str(BUNDLE.relative_to(ROOT)),
            "sha256": sha256_file(BUNDLE),
            "bytes": BUNDLE.stat().st_size,
            "wav_count": len(members),
            "uncompressed_bytes": total_bytes,
            "negative_hours_16k_s16le": total_bytes / 32000 / 3600,
            "speakers": len(speakers),
            "speaker_counts": dict(sorted(speakers.items())),
            "speeds": dict(sorted(speeds.items())),
        },
        "holdout": {
            "rows": len(holdout),
            "bundle_coverage": len(bundle_recordings & holdout_recordings),
            "holdout_only": len(holdout_recordings - bundle_recordings),
        },
        "training_provenance": {
            "corpus_sha256": corpus.get("corpus_sha256"),
            "training_recordings": len(train_recordings),
            "overlap_with_bundle": len(bundle_recordings & train_recordings),
        },
        "assessment": {},
    }
    overlap = len(bundle_recordings & train_recordings)
    report["assessment"] = {
        "independent_of_training": overlap == 0,
        "overlap_count": overlap,
        "usable_as_dev_real_negative": overlap == 0 and len(speakers) >= 2,
        "note": ("Bundle already reserved as holdout in build/himia-hardneg-20260928; "
                 "no train overlap detected" if overlap == 0
                 else "Bundle overlaps training provenance; not usable as independent negative"),
    }
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
