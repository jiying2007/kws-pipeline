#!/usr/bin/env python3
"""Convert IFORD gate56/gate57 chain replay events into harness JSONL.

Chain reports (build/iford-gate56/chain-<suite>-calibrated.json,
build/iford-gate57/full.json) persist events as [[block, keyword_id], ...];
the frozen slot table lives in build/iford-gate49/<suite>-0.npz["info"]["spans"],
exported to JSON by plan/extract_iford_spans.py.

  python3 eval/iford_chain_adapter.py \
      --spans build/baseline-56/spans/mixed.json \
      --report build/iford-gate56/chain-mixed-calibrated.json \
      --variant old_cal --suite mixed --out-dir build/baseline-56/mixed

Mapping follows tools/codex_assets/iford_continuous.py:split:
an event belongs to a slot when start_block <= block < end_block.
Chain replay carries no per-event confidence; each detection gets 1.0,
so a threshold sweep over this input has a single operating point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

BLOCK_SECONDS = 0.04


def load_spans(path: pathlib.Path) -> list[list]:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("spans", data.get("slots"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: spans must be a non-empty list")
    spans = []
    for index, item in enumerate(data):
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise ValueError(f"{path}: span {index} must be [start, end, label, pcm?]")
        start, end, label = int(item[0]), int(item[1]), int(item[2])
        if end <= start:
            raise ValueError(f"{path}: span {index} has non-positive length")
        pcm = str(item[3]) if len(item) > 3 and item[3] is not None else None
        spans.append([start, end, label, pcm])
    return spans


def select_events(report: dict, variant: str | None = None,
                  suite: str | None = None) -> list:
    """Accept a bare variant, a variant map, or a suite->variant map."""
    if isinstance(report.get("events"), list):
        return report["events"]
    node = report
    if suite is not None:
        if suite not in report or not isinstance(report[suite], dict):
            raise ValueError(f"report missing suite {suite!r}; "
                             f"available: {sorted(report)}")
        node = report[suite]
    if variant is not None:
        if variant not in node or not isinstance(node[variant], dict):
            raise ValueError(f"report missing variant {variant!r}; "
                             f"available: {sorted(node)}")
        node = node[variant]
    events = node.get("events") if isinstance(node, dict) else None
    if not isinstance(events, list):
        raise ValueError("selected node has no events list")
    return events


def convert_events(events: list, spans: list[list], *,
                   block_s: float = BLOCK_SECONDS, prefix: str = "iford",
                   suite: str = "", scenario: str | None = None,
                   confidence: float = 1.0,
                   confidences: list[float] | None = None) -> tuple[list[dict], list[dict], dict]:
    if not (isinstance(block_s, (int, float)) and block_s > 0):
        raise ValueError("block_s must be positive")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0,1]")
    if confidences is not None and len(confidences) != len(events):
        raise ValueError("confidences length must match events")

    tag = f"{prefix}-{suite}" if suite else prefix
    references: list[dict] = []
    for index, (start, end, label, pcm) in enumerate(spans):
        duration = round((end - start) * block_s, 6)
        expected = (
            [{"keyword_id": int(label), "start_s": 0.0, "end_s": duration}]
            if label > 0 else []
        )
        row = {
            "recording": f"{tag}-{index:04d}",
            "duration_s": duration,
            "expected": expected,
            "slot_index": index,
            "start_block": start,
            "end_block": end,
        }
        if pcm is not None:
            row["pcm_sha256"] = pcm
        if scenario is not None:
            row["scenario"] = scenario
        elif suite:
            row["scenario"] = suite
        references.append(row)

    detections: list[dict] = []
    for index, item in enumerate(events):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"event {item!r} must be [block, keyword_id]")
        block, word = int(item[0]), int(item[1])
        score = (float(confidences[index]) if confidences is not None
                 else float(confidence))
        score = min(max(score, 0.0), 1.0)
        owner = None
        for index, (start, end, _label, _pcm) in enumerate(spans):
            if start <= block < end:
                owner = index
                break
        if owner is None:
            raise ValueError(f"event block {block} outside slot table")
        start, end, _label, _pcm = spans[owner]
        duration = (end - start) * block_s
        time_s = round(min(max((block - start) * block_s, 0.0), duration), 6)
        detections.append({
            "recording": references[owner]["recording"],
            "keyword_id": word,
            "time_s": time_s,
            "confidence": score,
        })

    meta = {
        "schema": "iford-chain-adapter-v1",
        "suite": suite,
        "block_seconds": block_s,
        "slots": len(spans),
        "positive_slots": sum(1 for row in references if row["expected"]),
        "negative_slots": sum(1 for row in references if not row["expected"]),
        "events": len(events),
        "detections": len(detections),
        "confidence": float(confidence),
        "confidence_source": "per-event" if confidences is not None else "constant",
    }
    return references, detections, meta


def write_outputs(out_dir: pathlib.Path, references: list[dict],
                  detections: list[dict], meta: dict) -> None:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("references.jsonl", references),
                       ("detections.jsonl", detections)):
        (out_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    for row in rows),
            encoding="utf-8",
        )
    (out_dir / "adapter-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spans", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--suite", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", default="iford")
    parser.add_argument("--block-s", type=float, default=BLOCK_SECONDS)
    parser.add_argument("--confidence", type=float, default=1.0)
    args = parser.parse_args(argv)
    spans = load_spans(pathlib.Path(args.spans))
    report = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))
    events = select_events(report, args.variant, args.suite or None)
    refs, dets, meta = convert_events(
        events, spans, block_s=args.block_s, prefix=args.prefix,
        suite=args.suite, confidence=args.confidence,
    )
    meta["spans"] = str(args.spans)
    meta["report"] = str(args.report)
    meta["spans_sha256"] = hashlib.sha256(
        json.dumps(spans, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    meta["report_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    write_outputs(pathlib.Path(args.out_dir), refs, dets, meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
