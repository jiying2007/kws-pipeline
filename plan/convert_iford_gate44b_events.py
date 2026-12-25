#!/usr/bin/env python3
"""Convert exported Gate44B per-event replay into harness JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import iford_chain_adapter as ca  # noqa: E402

SCHEMA = "kws-iford-gate44b-events-v1"
OUTPUT_SCHEMA = "iford-gate44b-converter-v1"


def load_events(path: pathlib.Path) -> dict:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: expected schema {SCHEMA}")
    suites = data.get("suites")
    if not isinstance(suites, dict) or not suites:
        raise ValueError(f"{path}: suites must be a non-empty object")
    return data


def split_events(events: list) -> tuple[list[list], list[float]]:
    pairs, confidences = [], []
    for index, item in enumerate(events):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"event {index} must be [block, keyword_id, confidence?, source?]")
        pairs.append([int(item[0]), int(item[1])])
        confidence = float(item[2]) if len(item) > 2 else 1.0
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"event {index}: confidence must be in [0,1]")
        confidences.append(confidence)
    return pairs, confidences


def convert(data: dict, *, prefix: str, block_s: float) -> tuple[list[dict], list[dict], dict]:
    references: list[dict] = []
    detections: list[dict] = []
    suite_meta: dict[str, dict] = {}
    for suite in sorted(data["suites"]):
        node = data["suites"][suite]
        if not isinstance(node, dict):
            raise ValueError(f"suite {suite}: expected object")
        raw_spans = node.get("spans")
        if not isinstance(raw_spans, list) or not raw_spans:
            raise ValueError(f"suite {suite}: spans must be a non-empty list")
        spans = ca.load_spans_from_list(raw_spans) if hasattr(ca, "load_spans_from_list") else raw_spans
        normalized_spans = []
        for index, item in enumerate(spans):
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                raise ValueError(f"suite {suite}: span {index} must be [start, end, label, pcm?]")
            start, end, label = int(item[0]), int(item[1]), int(item[2])
            if end <= start:
                raise ValueError(f"suite {suite}: span {index} has non-positive length")
            pcm = str(item[3]) if len(item) > 3 and item[3] is not None else None
            normalized_spans.append([start, end, label, pcm])
        events = node.get("events")
        if not isinstance(events, list):
            raise ValueError(f"suite {suite}: events must be a list")
        pairs, confidences = split_events(events)
        refs, dets, meta = ca.convert_events(
            pairs, normalized_spans, block_s=block_s, prefix=prefix,
            suite=suite, confidences=confidences,
        )
        references.extend(refs)
        detections.extend(dets)
        suite_meta[suite] = {
            "spans": len(normalized_spans),
            "events": len(pairs),
            "references": len(refs),
            "detections": len(dets),
            "confidence_source": "per-event",
        }
    meta = {
        "schema": OUTPUT_SCHEMA,
        "source_schema": SCHEMA,
        "block_seconds": block_s,
        "prefix": prefix,
        "suites": suite_meta,
        "references": len(references),
        "detections": len(detections),
        "configuration": data.get("configuration", {}),
    }
    return references, detections, meta


def write_outputs(out_dir: pathlib.Path, references: list[dict],
                  detections: list[dict], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("references.jsonl", references), ("detections.jsonl", detections)):
        (out_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
    (out_dir / "adapter-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--prefix", default="iford44b")
    parser.add_argument("--block-seconds", type=float, default=ca.BLOCK_SECONDS)
    args = parser.parse_args(argv)

    data = load_events(args.events)
    references, detections, meta = convert(
        data, prefix=args.prefix, block_s=args.block_seconds)
    write_outputs(args.out_dir, references, detections, meta)
    meta["events_sha256"] = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (args.out_dir / "adapter-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
