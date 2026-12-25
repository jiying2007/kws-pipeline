#!/usr/bin/env python3
"""Training-label source preflight — report readiness of both legal paths.

Product admission (tools/source_lineage_admission.validate_admission under
REAL_MODE) accepts exactly two label authorities:

  A. human v2 review receipts (review_history, speech-label-admission)
  B. three-ASR unanimous machine consensus training labels (consensus_record,
     speech-asr-consensus) — training-only, never evaluation/qualification gold

This tool never re-implements either validator. It calls
speech_label_admission.latest_review and speech_asr_consensus.validate_consensus_record
on supplied records, counts accepted positive labels by keyword_id, and compares
against gates.qualification.min_positive_per_keyword for both product keywords.
Missing input is an honest FAIL, never a silent skip.

Usage:
    python3 plan/training_label_source_preflight.py \
        --reviews <v2-review.jsonl> \
        --consensus <consensus.jsonl> \
        --gates <plan/gates.json> \
        --out <preflight.json>
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import speech_label_admission as sla  # noqa: E402
import speech_asr_consensus as sac  # noqa: E402

PRODUCT_KEYWORDS = (1, 2)


def _summarize(accepted: collections.Counter, invalid: int,
               first_errors: list[str], floor: int) -> dict:
    by_keyword = {str(k): accepted.get(k, 0) for k in PRODUCT_KEYWORDS}
    missing = [k for k in PRODUCT_KEYWORDS if accepted.get(k, 0) < floor]
    return {
        "accepted_positive_by_keyword": by_keyword,
        "valid_records": sum(accepted.values()),
        "invalid_records": invalid,
        "first_errors": first_errors[:5],
        "min_positive_per_keyword": floor,
        "missing_keywords": missing,
        "ready": not missing and invalid == 0 and sum(accepted.values()) > 0,
    }


def evaluate(review_rows: list[dict], consensus_rows: list[dict], gates: dict) -> dict:
    floor = gates.get("qualification", {}).get("min_positive_per_keyword", 0)

    # Path A: group revision chains by exact recording identity, then delegate
    # chain validation and latest-accepted decision to the owning module.
    chains: dict[tuple, list[dict]] = collections.defaultdict(list)
    for row in review_rows:
        key = (row.get("source_id"), row.get("file_sha256"))
        chains[key].append(row)
    accepted_h = collections.Counter()
    invalid_h = 0
    errors_h: list[str] = []
    for chain in chains.values():
        try:
            latest = sla.latest_review(chain)
        except (ValueError, KeyError, TypeError) as exc:
            invalid_h += 1
            if len(errors_h) < 5:
                errors_h.append(str(exc))
            continue
        if latest.get("kind") == "positive" and type(latest.get("keyword_id")) is int:
            accepted_h[latest["keyword_id"]] += 1
    path_a = _summarize(accepted_h, invalid_h, errors_h, floor)

    # Path B: each consensus record is self-contained and already binds its
    # frozen three-ASR recognizer policy; delegate to the owning validator.
    accepted_m = collections.Counter()
    invalid_m = 0
    errors_m: list[str] = []
    for row in consensus_rows:
        try:
            sac.validate_consensus_record(row)
        except (ValueError, KeyError, TypeError) as exc:
            invalid_m += 1
            if len(errors_m) < 5:
                errors_m.append(str(exc))
            continue
        if row.get("kind") == "positive" and type(row.get("keyword_id")) is int:
            accepted_m[row["keyword_id"]] += 1
    path_b = _summarize(accepted_m, invalid_m, errors_m, floor)

    blockers: list[str] = []
    if not path_a["ready"]:
        blockers.append("human v2 review path not ready: "
                        f"missing keywords={path_a['missing_keywords']}, "
                        f"invalid_chains={path_a['invalid_records']}")
    if not path_b["ready"]:
        blockers.append("three-ASR consensus path not ready: "
                        f"missing keywords={path_b['missing_keywords']}, "
                        f"invalid_records={path_b['invalid_records']}")
    return {
        "schema": "kws-training-label-source-preflight-v1",
        "valid": path_a["ready"] or path_b["ready"],
        "policy": "tools/source_lineage_admission.validate_admission(REAL_MODE)",
        "paths": {"human_v2_review": path_a, "three_asr_consensus": path_b},
        "blockers": blockers,
    }


def _read_jsonl(path: pathlib.Path | None) -> list[dict]:
    if not path or not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=pathlib.Path)
    parser.add_argument("--consensus", type=pathlib.Path)
    parser.add_argument("--gates", type=pathlib.Path,
                        default=ROOT / "plan" / "gates.json")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    report = evaluate(_read_jsonl(args.reviews), _read_jsonl(args.consensus), gates)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
