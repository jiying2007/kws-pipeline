#!/usr/bin/env python3
"""Unified iteration evaluation harness (iteration plan week 1-2).

Wraps the existing authoritative event scorer (eval/score_events.py) and adds
the pieces the iteration plan needs:

  score        FRR / FAR / latency summary with Wilson and Poisson upper bounds
  curve        threshold sweep -> FRR at fixed FAR operating point
  compare      speaker-clustered paired bootstrap (primary metric = worst-keyword FRR)
  check-gates  validate a summary + system metrics against plan/gates.json
  validate-record  validate an experiment record against plan/experiment-template.json

Standard library only. References/detections use the same JSONL schema as
eval/score_events.py:

references: {"recording","duration_s","expected":[{"keyword_id","start_s","end_s"}], ...}
detections: {"recording","keyword_id","time_s","confidence"}
references may additionally carry speaker_id / scenario / distance_m for slices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import score_events as se  # noqa: E402

DEFAULT_GATES = ROOT / "plan" / "gates.json"
DEFAULT_RECORD_TEMPLATE = ROOT / "plan" / "experiment-template.json"
Z95_ONE_SIDED = 1.6448536269514722


def load_json(path: pathlib.Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def wilson_upper(successes: int, trials: int, z: float = Z95_ONE_SIDED) -> float:
    """One-sided Wilson score upper bound for a binomial proportion."""
    if trials <= 0:
        return 1.0
    if successes < 0 or successes > trials:
        raise ValueError("successes must be in [0, trials]")
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    centre = p + z2 / (2.0 * trials)
    margin = z * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials))
    return min(1.0, (centre + margin) / denom)


def _validate(refs: list[dict], dets: list[dict], pre_ms: float, post_ms: float):
    recordings = se.validate_recordings(refs)
    detections = se.validate_detections(dets, recordings)
    return recordings, detections, pre_ms / 1000.0, post_ms / 1000.0


def _filter_threshold(detections: dict[str, list[dict]], threshold: float | None):
    if threshold is None:
        return detections
    return {
        name: [item for item in items if item["confidence"] >= threshold]
        for name, items in detections.items()
    }


def _slice_values(rows: list[dict]) -> dict[str, dict[str, list[str]]]:
    """Map slice-name -> slice-value -> recording names (metadata from reference rows)."""
    result: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = str(row.get("recording", ""))
        for key in ("scenario", "distance_m", "condition", "slice"):
            if row.get(key) is not None:
                result[key][str(row[key])].append(name)
    return result


def _evaluate(refs, dets, pre_ms, post_ms, threshold=None):
    recordings, detections, pre_s, post_s = _validate(refs, dets, pre_ms, post_ms)
    detections = _filter_threshold(detections, threshold)
    summary, false_accepts, false_rejects = se.score(recordings, detections, pre_s, post_s)
    summary = dict(summary)
    summary["operating_point"] = {"threshold": threshold}
    summary["frr_upper95"] = wilson_upper(
        summary["false_rejects"], summary["expected"]
    )
    for keyword, stats in summary["per_keyword"].items():
        stats["frr_upper95"] = wilson_upper(
            stats["false_rejects"], stats["expected"]
        )
    summary["worst_keyword_frr"] = max(
        (stats["frr"] for stats in summary["per_keyword"].values() if stats["expected"]),
        default=0.0,
    )
    slices = {}
    for slice_name, groups in _slice_values(refs).items():
        slices[slice_name] = {}
        for value, names in groups.items():
            sub_rec = {n: recordings[n] for n in names if n in recordings}
            sub_det = {n: detections.get(n, []) for n in names if n in recordings}
            sub_summary, _, _ = se.score(sub_rec, sub_det, pre_s, post_s)
            slices[slice_name][value] = {
                "expected": sub_summary["expected"],
                "matched": sub_summary["matched"],
                "frr": sub_summary["frr"],
                "negative_hours": sub_summary["negative_recording_audio_hours"],
                "negative_false_accepts": sub_summary["negative_recording_false_accepts"],
            }
    summary["slices"] = slices
    return summary, false_accepts, false_rejects


def cmd_score(args) -> int:
    refs = se.load_jsonl(pathlib.Path(args.references))
    dets = se.load_jsonl(pathlib.Path(args.detections))
    summary, _, _ = _evaluate(refs, dets, args.pre_ms, args.post_ms, args.threshold)
    text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_curve(args) -> int:
    refs = se.load_jsonl(pathlib.Path(args.references))
    dets = se.load_jsonl(pathlib.Path(args.detections))
    recordings, detections, pre_s, post_s = _validate(refs, dets, args.pre_ms, args.post_ms)
    scores = sorted(
        {item["confidence"] for items in detections.values() for item in items},
        reverse=True,
    )
    gates = load_json(pathlib.Path(args.gates) if args.gates else DEFAULT_GATES)
    confidence = gates.get("bootstrap", {}).get("confidence", 0.95)
    thresholds = args.threshold if args.threshold else [None] + scores
    points = []
    for threshold in thresholds:
        filtered = _filter_threshold(detections, threshold)
        summary, _, _ = se.score(recordings, filtered, pre_s, post_s)
        hours = summary["negative_recording_audio_hours"]
        false_accepts = summary["negative_recording_false_accepts"]
        required = (se.required_negative_hours(false_accepts, args.target_far,
                                              confidence=confidence)
                    if hours and hours > 0 else None)
        points.append(
            {
                "threshold": threshold,
                "expected": summary["expected"],
                "matched": summary["matched"],
                "frr": summary["frr"],
                "worst_keyword_frr": max(
                    (stats["frr"] for stats in summary["per_keyword"].values()
                     if stats["expected"]),
                    default=0.0,
                ),
                "negative_hours": hours,
                "negative_false_accepts": false_accepts,
                "negative_far_per_hour": summary["negative_recording_far_per_hour"],
                "negative_far_upper95_per_hour": summary[
                    "negative_recording_far_upper_95_per_hour"
                ],
                "required_negative_hours": required,
                "exposure_ok": bool(hours and required is not None
                                    and hours >= required),
                "p95_post_end_latency_ms": summary["p95_post_end_latency_ms"],
            }
        )
    far_feasible = [
        point for point in points
        if point["negative_far_per_hour"] is not None
        and point["negative_far_per_hour"] <= args.target_far
    ]
    feasible = [point for point in far_feasible if point["exposure_ok"]]
    exposure_limited = [point for point in far_feasible if not point["exposure_ok"]]
    selected = min(
        feasible,
        key=lambda point: (
            point["worst_keyword_frr"],
            point["p95_post_end_latency_ms"],
            -(point["threshold"] or 0.0),
        ),
    ) if feasible else None
    if feasible:
        status = "OK"
    elif exposure_limited:
        status = "INSUFFICIENT_EXPOSURE"
    else:
        status = "NO_OPERATING_POINT"
    report = {
        "schema": "kws-iteration-curve-v1",
        "target_far_per_hour": args.target_far,
        "confidence": confidence,
        "status": status,
        "far_feasible_points": len(far_feasible),
        "exposure_limited_points": len(exposure_limited),
        "points": points,
        "selected": selected,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _cluster_stats(refs, dets, pre_ms, post_ms, threshold):
    recordings, detections, pre_s, post_s = _validate(refs, dets, pre_ms, post_ms)
    detections = _filter_threshold(detections, threshold)
    clusters: dict[str, list[str]] = defaultdict(list)
    for row in refs:
        name = str(row["recording"])
        key = row.get("speaker_id") or row.get("speaker") or name
        clusters[str(key)].append(name)
    stats = {}
    for key, names in clusters.items():
        sub_rec = {n: recordings[n] for n in names}
        sub_det = {n: detections.get(n, []) for n in names}
        summary, _, _ = se.score(sub_rec, sub_det, pre_s, post_s)
        stats[key] = {
            "keywords": {
                keyword: {"expected": item["expected"],
                          "false_rejects": item["false_rejects"]}
                for keyword, item in summary["per_keyword"].items()
            },
            "negative_hours": summary["negative_recording_audio_hours"],
            "negative_false_accepts": summary["negative_recording_false_accepts"],
        }
    return stats


def _aggregate(stats: dict, clusters: list[str]) -> dict:
    expected: dict[str, int] = defaultdict(int)
    rejects: dict[str, int] = defaultdict(int)
    hours = 0.0
    false_accepts = 0
    for key in clusters:
        item = stats[key]
        for keyword, values in item["keywords"].items():
            expected[keyword] += values["expected"]
            rejects[keyword] += values["false_rejects"]
        hours += item["negative_hours"]
        false_accepts += item["negative_false_accepts"]
    per_keyword = {
        keyword: (rejects[keyword] / expected[keyword] if expected[keyword] else 0.0)
        for keyword in expected
    }
    return {
        "worst_keyword_frr": max(per_keyword.values(), default=0.0),
        "per_keyword_frr": per_keyword,
        "negative_far_per_hour": (false_accepts / hours) if hours > 0 else 0.0,
    }


def cmd_compare(args) -> int:
    refs = se.load_jsonl(pathlib.Path(args.references))
    base_dets = se.load_jsonl(pathlib.Path(args.baseline_detections))
    cand_dets = se.load_jsonl(pathlib.Path(args.candidate_detections))
    gates = load_json(pathlib.Path(args.gates)) if args.gates else load_json(DEFAULT_GATES)
    margin = float(gates.get("non_inferiority_margin", 0.01))
    far_tolerance = float(gates.get("far_parity_abs_per_hour", 0.1))
    boot = gates.get("bootstrap", {})
    samples = int(args.samples or boot.get("samples", 2000))
    seed = int(args.seed if args.seed is not None else boot.get("seed", 12345))
    confidence = float(boot.get("confidence", 0.95))

    base_stats = _cluster_stats(refs, base_dets, args.pre_ms, args.post_ms, args.threshold)
    cand_stats = _cluster_stats(refs, cand_dets, args.pre_ms, args.post_ms, args.threshold)
    clusters = sorted(set(base_stats) & set(cand_stats))
    if not clusters:
        raise ValueError("no shared speaker clusters between baseline and candidate")

    base_point = _aggregate(base_stats, clusters)
    cand_point = _aggregate(cand_stats, clusters)
    rng = random.Random(seed)
    diffs_worst, diffs_far = [], []
    for _ in range(samples):
        draw = [rng.choice(clusters) for _ in clusters]
        base = _aggregate(base_stats, draw)
        cand = _aggregate(cand_stats, draw)
        diffs_worst.append(cand["worst_keyword_frr"] - base["worst_keyword_frr"])
        diffs_far.append(
            cand["negative_far_per_hour"] - base["negative_far_per_hour"]
        )
    alpha = (1.0 - confidence) / 2.0
    lo = se.percentile(diffs_worst, alpha)
    hi = se.percentile(diffs_worst, 1.0 - alpha)
    far_lo = se.percentile(diffs_far, alpha)
    far_hi = se.percentile(diffs_far, 1.0 - alpha)
    point_diff = cand_point["worst_keyword_frr"] - base_point["worst_keyword_frr"]
    if hi <= margin and lo < 0.0:
        verdict = "PROMOTE"
    elif hi <= margin:
        verdict = "NON_INFERIOR"
    else:
        verdict = "REJECT"
    far_ok = (cand_point["negative_far_per_hour"]
              <= base_point["negative_far_per_hour"] + far_tolerance)
    if not far_ok:
        verdict = "REJECT"
    report = {
        "schema": "kws-iteration-compare-v1",
        "clusters": len(clusters),
        "samples": samples,
        "seed": seed,
        "confidence": confidence,
        "threshold": args.threshold,
        "baseline": base_point,
        "candidate": cand_point,
        "primary_metric": "worst_keyword_frr",
        "difference_point": point_diff,
        "difference_ci": [lo, hi],
        "negative_far_difference_ci": [far_lo, far_hi],
        "non_inferiority_margin": margin,
        "far_parity": {
            "baseline_per_hour": base_point["negative_far_per_hour"],
            "candidate_per_hour": cand_point["negative_far_per_hour"],
            "tolerance_abs_per_hour": far_tolerance,
            "ok": bool(far_ok),
        },
        "verdict": verdict,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if verdict != "REJECT" else 2


def _check(checks: list, name: str, value, limit, ok: bool, note: str = "") -> None:
    checks.append({"name": name, "value": value, "limit": limit, "ok": bool(ok),
                   "note": note})


def evaluate_gates(summary: dict, gates: dict, system: dict | None = None) -> dict:
    qual = gates.get("qualification", {})
    system = system or {}
    checks: list[dict] = []

    def gate(name: str, value, limit, comparison: str = "max") -> None:
        if value is None:
            _check(checks, name, None, limit, False, "missing")
            return
        if comparison == "max":
            _check(checks, name, value, limit, value <= limit)
        else:
            _check(checks, name, value, limit, value >= limit)

    gate("overall_frr", summary.get("frr"), qual.get("overall_frr_max"))
    gate("overall_frr_upper95", summary.get("frr_upper95"),
         qual.get("overall_frr_upper95_max"))
    gate("negative_far_upper95_per_hour",
         summary.get("negative_recording_far_upper_95_per_hour"),
         qual.get("far_upper95_per_hour_max"))
    gate("negative_far_per_hour", summary.get("negative_recording_far_per_hour"),
         qual.get("far_per_hour_max"))
    gate("negative_hours", summary.get("negative_recording_audio_hours"),
         qual.get("min_negative_hours"), "min")

    # The configured exposure floor must itself support the configured FAR
    # target at the configured confidence; otherwise a passing summary can
    # still have a FAR upper bound above the target.
    far_target = qual.get("far_per_hour_max")
    min_hours = qual.get("min_negative_hours")
    confidence = gates.get("bootstrap", {}).get("confidence", 0.95)
    if (min_hours is not None and far_target is not None
            and isinstance(far_target, (int, float)) and far_target > 0):
        needed = se.required_negative_hours(0, far_target, confidence=confidence)
        _check(checks, "gate_config_negative_hours_budget", min_hours, needed,
               min_hours >= needed,
               "configured exposure floor must bound FAR at target confidence")

    gate("p95_word_end_latency_ms", summary.get("p95_post_end_latency_ms"),
         qual.get("p95_word_end_latency_ms_max"))

    for keyword, stats in (summary.get("per_keyword") or {}).items():
        gate(f"keyword_{keyword}_frr", stats.get("frr"),
             qual.get("per_keyword_frr_max"))
        gate(f"keyword_{keyword}_frr_upper95", stats.get("frr_upper95"),
             qual.get("per_keyword_frr_upper95_max"))
        gate(f"keyword_{keyword}_positive_count", stats.get("expected"),
             qual.get("min_positive_per_keyword"), "min")

    if "speakers" in system:
        gate("speakers", system.get("speakers"), qual.get("min_speakers"), "min")
    if "p99_inference_ms" in system:
        gate("p99_inference_ms", system.get("p99_inference_ms"),
             qual.get("p99_inference_ms_max"))
    if "cpu_pct" in system:
        gate("cpu_pct", system.get("cpu_pct"), qual.get("cpu_pct_max"))
    if "rss_mb" in system:
        gate("rss_mb", system.get("rss_mb"), qual.get("rss_mb_max"))

    passed = all(item["ok"] for item in checks)
    return {
        "schema": "kws-iteration-gate-check-v1",
        "passed": passed,
        "failed": [item["name"] for item in checks if not item["ok"]],
        "checks": checks,
    }


def cmd_check_gates(args) -> int:
    summary = load_json(pathlib.Path(args.summary))
    gates = load_json(pathlib.Path(args.gates) if args.gates else DEFAULT_GATES)
    system = load_json(pathlib.Path(args.system)) if args.system else None
    report = evaluate_gates(summary, gates, system)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


RECORD_REQUIRED = (
    "schema", "id", "date", "hypothesis", "config_sha256", "model_sha256",
    "data_manifest_sha256", "dev_syn", "decision",
)


def _is_hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def joint_report_digest(report: dict) -> str:
    """Canonical digest of a joint report. Single implementation used by both
    the gate and the report emitter — never recompute this in a fixture."""
    return hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def validate_joint_report(report: dict, record: dict, gates: dict) -> list[str]:
    """Independently verify a joint FRR@FAR report for a promote decision.

    A record may claim ``joint_operating_point``; this re-derives every claim
    from the report itself and the gates config so an unpromotable model cannot
    be promoted by editing the record alone. Returns a list of errors (empty =
    pass); a non-dict or missing report always fails.
    """
    errors: list[str] = []
    claim = record.get("joint_operating_point")
    if not isinstance(claim, dict):
        return ["promote requires joint_operating_point evidence"]
    if not isinstance(report, dict):
        return ["promote requires a joint FRR@FAR report to verify"]
    if report.get("schema") != "kws-joint-frr-far-v1":
        errors.append("joint report schema must be kws-joint-frr-far-v1")

    claim_report_sha = claim.get("report_sha256")
    if not _is_hex64(claim_report_sha or ""):
        errors.append("joint_operating_point.report_sha256 must be a 64-char "
                      "lowercase hex digest")
    else:
        actual_sha = joint_report_digest(report)
        if actual_sha != claim_report_sha:
            errors.append("joint report digest does not match record")

    q = gates.get("qualification") if isinstance(gates, dict) else None
    if not isinstance(q, dict):
        return errors + ["gates config missing qualification section"]

    cfg_far = q.get("far_per_hour_max")
    cfg_frr = q.get("overall_frr_max")
    cfg_hours = q.get("min_negative_hours")
    if report.get("target_far_per_hour") != cfg_far:
        errors.append("joint report target_far_per_hour does not match gates")
    if report.get("target_frr") != cfg_frr:
        errors.append("joint report target_frr does not match gates")
    hours = report.get("negative_hours")
    if not isinstance(hours, (int, float)) or hours < cfg_hours:
        errors.append(f"joint negative exposure {hours!r}h < required {cfg_hours}h")

    models = report.get("models")
    if not isinstance(models, dict) or not models:
        return errors + ["joint report has no models"]
    viable_models = 0
    for name, model in sorted(models.items()):
        if not isinstance(model, dict):
            errors.append(f"joint model {name} is not an object")
            continue
        if model.get("status") != "OK":
            errors.append(f"joint model {name} status is {model.get('status')!r}, "
                          "not OK")
        if not model.get("joint_viable_thresholds"):
            errors.append(f"joint model {name} has no viable operating point")
        else:
            viable_models += 1
        for point in model.get("points", []):
            if point.get("joint_viable"):
                if point.get("degenerate"):
                    errors.append(f"joint model {name} viable point is degenerate")
                if point.get("far_per_hour") is None or \
                        point["far_per_hour"] > cfg_far:
                    errors.append(f"joint model {name} viable point exceeds FAR gate")
                if point.get("far_upper_per_hour") is None or \
                        point["far_upper_per_hour"] > cfg_far:
                    errors.append(f"joint model {name} viable point exceeds FAR "
                                  "upper bound gate")
                if point.get("worst_keyword_frr") is None or \
                        point["worst_keyword_frr"] > cfg_frr:
                    errors.append(f"joint model {name} viable point exceeds FRR gate")
    if claim.get("viable_model_count") != viable_models or \
            claim.get("total_model_count") != len(models):
        errors.append("joint_operating_point model counts do not match report")
    return errors


def validate_record(record: dict, sealed_state: dict | None = None,
                    joint_report: dict | None = None,
                    gates: dict | None = None) -> dict:
    errors: list[str] = []
    for key in RECORD_REQUIRED:
        if key not in record:
            errors.append(f"missing field: {key}")
    if record.get("schema") != "kws-iteration-record-v1":
        errors.append("schema must be kws-iteration-record-v1")
    for key in ("config_sha256", "model_sha256", "data_manifest_sha256"):
        if not _is_hex64(record.get(key, "")):
            errors.append(f"{key} must be a 64-char lowercase hex digest")
    if record.get("decision") not in ("keep", "drop", "promote"):
        errors.append("decision must be keep, drop or promote")
    dev_syn = record.get("dev_syn")
    if not isinstance(dev_syn, dict):
        errors.append("dev_syn must be an object")
    elif record.get("decision") == "promote":
        if dev_syn.get("worst_keyword_frr") is None:
            errors.append("promote requires dev_syn.worst_keyword_frr")
        if dev_syn.get("negative_far_per_hour") is None:
            errors.append("promote requires dev_syn.negative_far_per_hour")

    if record.get("decision") == "promote":
        sealed = record.get("sealed_evaluation")
        if not isinstance(sealed, dict):
            errors.append("promote requires sealed_evaluation")
        else:
            for key in ("manifest_sha256", "report_sha256"):
                if not _is_hex64(sealed.get(key, "")):
                    errors.append(f"sealed_evaluation.{key} must be a 64-char "
                                  "lowercase hex digest")
            if not isinstance(sealed.get("commit"), str) or not sealed["commit"]:
                errors.append("sealed_evaluation.commit is required")
            if sealed_state is None:
                errors.append("promote requires a consumed sealed gate state")
            else:
                if sealed_state.get("status") != "CONSUMED":
                    errors.append("sealed gate state is not CONSUMED")
                history = sealed_state.get("history") or []
                if len(history) != 1:
                    errors.append("sealed gate history must have exactly one "
                                  f"consumption, got {len(history)}")
                else:
                    item = history[0]
                    if (item.get("report") or {}).get("sha256") != sealed.get(
                            "report_sha256"):
                        errors.append("sealed report digest does not match gate state")
                    if (sealed_state.get("manifest") or {}).get("sha256") != sealed.get(
                            "manifest_sha256"):
                        errors.append("sealed manifest digest does not match gate state")
                    if (sealed.get("commit") and item.get("commit") != sealed["commit"]):
                        errors.append("sealed commit does not match gate state")
        if gates is None:
            gates = load_json(DEFAULT_GATES)
        errors.extend(validate_joint_report(joint_report, record, gates))
    return {"schema": "kws-iteration-record-check-v1", "valid": not errors,
            "errors": errors}


def cmd_validate_record(args) -> int:
    record = load_json(pathlib.Path(args.record))
    state_path = pathlib.Path(args.sealed_state)
    sealed_state = load_json(state_path) if state_path.exists() else None
    joint_report = None
    if args.joint_report:
        joint_path = pathlib.Path(args.joint_report)
        if joint_path.exists():
            joint_report = load_json(joint_path)
    gates = load_json(pathlib.Path(args.gates)) if args.gates else load_json(DEFAULT_GATES)
    report = validate_record(record, sealed_state, joint_report, gates)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    return 0 if report["valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--references", required=True)
        p.add_argument("--detections", required=True)
        p.add_argument("--pre-ms", type=float, default=150.0)
        p.add_argument("--post-ms", type=float, default=500.0)

    p = sub.add_parser("score")
    common(p)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--out")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("curve")
    common(p)
    p.add_argument("--target-far", type=float, default=0.10)
    p.add_argument("--gates", default=None,
                   help="gates JSON for confidence (default: plan/gates.json)")
    p.add_argument("--threshold", type=float, action="append", default=None)
    p.add_argument("--out")
    p.set_defaults(func=cmd_curve)

    p = sub.add_parser("compare")
    p.add_argument("--references", required=True)
    p.add_argument("--baseline-detections", required=True)
    p.add_argument("--candidate-detections", required=True)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--pre-ms", type=float, default=150.0)
    p.add_argument("--post-ms", type=float, default=500.0)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--gates", default=None)
    p.add_argument("--out")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("check-gates")
    p.add_argument("--summary", required=True)
    p.add_argument("--gates", default=None)
    p.add_argument("--system", default=None)
    p.add_argument("--out")
    p.set_defaults(func=cmd_check_gates)

    p = sub.add_parser("validate-record")
    p.add_argument("--record", required=True)
    p.add_argument("--sealed-state",
                   default=str(ROOT / "plan" / "sealed-use.json"),
                   help="sealed gate state JSON (default: plan/sealed-use.json)")
    p.add_argument("--joint-report", default=None,
                   help="joint FRR@FAR report JSON (required for promote)")
    p.add_argument("--gates", default=None,
                   help="gates JSON (default: plan/gates.json)")
    p.set_defaults(func=cmd_validate_record)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
