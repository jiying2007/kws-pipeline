#!/usr/bin/env python3
"""Convert an IFORD continuous/cascade replay report into harness JSONL.

Accepts reports written by tools/codex_assets/iford_continuous.py and
tools/codex_assets/iford_cascade.py style evaluators:

  {"slots": [[start_block, end_block, label, pcm_sha256], ...],
   "results": {"<mode>": {"rows": [
       {"label": 1, "events": [1], "hit_blocks": [123],
        "confidence": [0.91]}, ...]}}}

Outputs references.jsonl / detections.jsonl in the schema used by
eval/score_events.py and eval/iteration_report.py.

Word slot mapping is passed through unchanged (0 = negative slot,
1 = 小窝小窝, 2 = 你好小窝 in the IFORD research records).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

BLOCK_SECONDS = 0.04


def convert(report: dict, mode: str, block_s: float = BLOCK_SECONDS,
            prefix: str = "iford") -> tuple[list[dict], list[dict], dict]:
    slots = report.get("slots")
    results = report.get("results")
    if not isinstance(slots, list) or not slots:
        raise ValueError("report.slots must be a non-empty list")
    if not isinstance(results, dict) or mode not in results:
        raise ValueError(f"report.results missing mode {mode!r}; "
                         f"available: {sorted(results) if isinstance(results, dict) else None}")
    block = results[mode]
    rows = block.get("rows") if isinstance(block, dict) else None
    if not isinstance(rows, list) or len(rows) != len(slots):
        raise ValueError("rows length must match slots length")
    if not (isinstance(block_s, (int, float)) and block_s > 0):
        raise ValueError("block_s must be positive")

    references: list[dict] = []
    detections: list[dict] = []
    for index, (slot, row) in enumerate(zip(slots, rows)):
        if not isinstance(slot, list) or len(slot) < 4:
            raise ValueError(f"slot {index} must be [start_block, end_block, label, pcm]")
        start_block, end_block, label, pcm = slot[:4]
        if end_block <= start_block:
            raise ValueError(f"slot {index} has non-positive length")
        duration_s = round((end_block - start_block) * block_s, 6)
        recording = f"{prefix}-{mode}-{index:04d}"
        expected = []
        if int(label) > 0:
            expected.append(
                {"keyword_id": int(label), "start_s": 0.0, "end_s": duration_s}
            )
        references.append(
            {
                "recording": recording,
                "duration_s": duration_s,
                "pcm_sha256": str(pcm),
                "slot_index": index,
                "expected": expected,
            }
        )
        events = row.get("events") or []
        hit_blocks = row.get("hit_blocks") or []
        confidence = row.get("confidence") or []
        if len(events) != len(hit_blocks):
            raise ValueError(f"row {index}: events/hit_blocks length mismatch")
        for position, (word, hit_block) in enumerate(zip(events, hit_blocks)):
            time_s = (hit_block - start_block) * block_s
            time_s = min(max(time_s, 0.0), duration_s)
            score = float(confidence[position]) if position < len(confidence) else 1.0
            score = min(max(score, 0.0), 1.0)
            detections.append(
                {
                    "recording": recording,
                    "keyword_id": int(word),
                    "time_s": round(time_s, 6),
                    "confidence": score,
                }
            )
    meta = {
        "schema": "iford-report-adapter-v1",
        "mode": mode,
        "block_seconds": block_s,
        "slots": len(slots),
        "positive_slots": sum(1 for ref in references if ref["expected"]),
        "negative_slots": sum(1 for ref in references if not ref["expected"]),
        "detections": len(detections),
        "report_sha256": hashlib.sha256(
            json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    return references, detections, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--mode", default="continuous")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", default="iford")
    parser.add_argument("--block-s", type=float, default=BLOCK_SECONDS)
    args = parser.parse_args(argv)
    report = json.loads(pathlib.Path(args.report).read_text(encoding="utf-8"))
    references, detections, meta = convert(
        report, args.mode, args.block_s, args.prefix
    )
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "references.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in references) + "\n",
        encoding="utf-8",
    )
    (out_dir / "detections.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in detections) + "\n",
        encoding="utf-8",
    )
    (out_dir / "adapter-meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
