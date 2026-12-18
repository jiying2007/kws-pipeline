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
SPLIT = ROOT / "build/himia-hardneg-20260928/speaker-split.json"
ACCEPTED = ROOT / "build/himia-hardneg-20260928/real-hardneg-accepted.jsonl"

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

    # Speaker-level check: recording names in provenance are hashed paths, so
    # name overlap alone misses train/val leakage. Use speaker-split.json +
    # accepted hardneg rows, which feed training via real-hardneg-accepted.jsonl.
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    train_speakers = set(split.get("train_speakers", []))
    holdout_speakers = set(split.get("holdout_speakers", []))
    accepted_speakers = set()
    with ACCEPTED.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                accepted_speakers.add(json.loads(line).get("speaker_id", ""))
    bundled_speakers = set(speakers)
    contaminated = (train_speakers | accepted_speakers) & bundled_speakers
    clean_speakers = bundled_speakers - contaminated
    holdout_rows = [row for row in holdout
                    if str(row.get("speaker_id", "")).replace("himia-", "")
                    in holdout_speakers]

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
            "recording_name_overlap_with_bundle": len(bundle_recordings & train_recordings),
        },
        "speaker_isolation": {
            "train_speakers": sorted(train_speakers),
            "holdout_speakers": sorted(holdout_speakers),
            "accepted_hardneg_speakers": sorted(accepted_speakers),
            "contaminated_speakers": sorted(contaminated),
            "clean_speakers": sorted(clean_speakers),
            "holdout_rows": len(holdout_rows),
        },
        "assessment": {},
    }
    holdout_clean = len(clean_speakers) >= 2 and not (clean_speakers - holdout_speakers)
    report["assessment"] = {
        "bundle_fully_independent": not contaminated,
        "contaminated_speaker_count": len(contaminated),
        "clean_holdout_speakers": len(clean_speakers),
        "usable_as_independent_negative_rows": len(holdout_rows) if holdout_clean else 0,
        "note": ("Whole bundle is contaminated by train speakers; only "
                 f"{len(clean_speakers)} holdout speakers ({len(holdout_rows)} rows) "
                 "are usable as independent negatives" if contaminated
                 else "Whole bundle is clean"),
    }
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
