#!/usr/bin/env python3
"""Training-label source preflight — report readiness of both legal paths.

Product admission (tools/source_lineage_admission.validate_admission under
REAL_MODE) accepts exactly two label authorities:

  A. human v2 review receipts (review_history, speech-label-admission)
  B. three-ASR unanimous machine consensus training labels (consensus_record,
     speech-asr-consensus) — training-only, never evaluation/qualification gold

This tool never re-implements either validator. Path A calls
speech_label_admission.latest_review on supplied review chains. Path B calls
speech_asr_consensus.validate_consensus_record AND authenticates every consensus
row through the live asr_source_resolver (resolve_source_context +
verify_source_context) — the exact check that
speech_asr_consensus.admission_from_consensus requires to set
ctc_training_allowed=true. Structural consensus validity alone is NOT enough:
without a reviewed production train root and --evidence-dir, Path B is an
honest PENDING_EXTERNAL_VERIFICATION FAIL, never a silent skip or gate bypass.
Counts accepted positive labels by keyword_id, and compares against
gates.qualification.min_positive_per_keyword for both product keywords.

Usage:
    python3 plan/training_label_source_preflight.py \
        --reviews <v2-review.jsonl> \
        --consensus <consensus.jsonl> \
        --evidence-dir <KWS_ASR_EVIDENCE_DIR> \
        --gates <plan/gates.json> \
        --out <preflight.json>
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import asr_source_resolver as asr  # noqa: E402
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


def _verify_consensus_source(row: dict, *, evidence_dir: str | None, session=None) -> None:
    """Authenticate one consensus row with the same live resolver REAL_MODE uses."""
    sac.validate_consensus_record(row)
    if not evidence_dir:
        raise ValueError("PENDING_EXTERNAL_VERIFICATION: --evidence-dir / "
                         "KWS_ASR_EVIDENCE_DIR is required for machine consensus")
    context = asr.resolve_source_context(row, evidence_dir=evidence_dir, session=session)
    asr.verify_source_context(context, row)


def evaluate(review_rows: list[dict], consensus_rows: list[dict], gates: dict,
             *, evidence_dir: str | None = None) -> dict:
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

    # Path B: structural consensus validity is not training admission. Every
    # record must additionally resolve against a reviewed production train root
    # via the live resolver, exactly as admission_from_consensus requires.
    accepted_m = collections.Counter()
    invalid_m = 0
    errors_m: list[str] = []
    session_cm = (asr.source_verification_session(evidence_dir)
                  if evidence_dir else contextlib.nullcontext())
    with session_cm as session:
        for row in consensus_rows:
            try:
                _verify_consensus_source(row, evidence_dir=evidence_dir, session=session)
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
        suffix = ("; live train-root source verification required "
                  "(PENDING_EXTERNAL_VERIFICATION: --evidence-dir / "
                  "KWS_ASR_EVIDENCE_DIR)" if not evidence_dir else "")
        blockers.append("three-ASR consensus path not ready: "
                        f"missing keywords={path_b['missing_keywords']}, "
                        f"invalid_records={path_b['invalid_records']}{suffix}")
    return {
        "schema": "kws-training-label-source-preflight-v1",
        "valid": path_a["ready"] or path_b["ready"],
        "policy": "tools/source_lineage_admission.validate_admission(REAL_MODE)",
        "source_verification": {
            "path_b": "asr_source_resolver.resolve_source_context+verify_source_context",
            "live_resolver_required": True,
            "evidence_dir_provided": bool(evidence_dir),
        },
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
    parser.add_argument("--evidence-dir", type=pathlib.Path,
                        default=os.environ.get("KWS_ASR_EVIDENCE_DIR"))
    parser.add_argument("--gates", type=pathlib.Path,
                        default=ROOT / "plan" / "gates.json")
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    evidence_dir = str(args.evidence_dir) if args.evidence_dir else None
    report = evaluate(_read_jsonl(args.reviews), _read_jsonl(args.consensus), gates,
                      evidence_dir=evidence_dir)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
