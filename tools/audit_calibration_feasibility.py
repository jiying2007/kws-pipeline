#!/usr/bin/env python3
"""Read-only prospective diagnostics for explicitly opened calibration results.

Uses saved conditional outcomes, never a scorer, model, new cut selection, or
blind-data discovery. SHA pins bind bytes; the opened declaration is not proof
of external secrecy or of the history of renamed inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sys

REQUEST_SCHEMA = "kws-calibration-feasibility-request-v1"
REPORT_SCHEMA = "kws-calibration-feasibility-diagnostic-v1"
INPUTS = ("design", "scores", "thresholds", "calibration")
MAX_BYTES = 64 * 1024 * 1024
SHA = re.compile(r"[a-f0-9]{64}\Z")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def reject_constant(_):
    raise ValueError("non-finite JSON constant")


def finite_json_float(value):
    number = float(value)
    need(math.isfinite(number), "non-finite JSON number")
    return number


def document(path, label, expected=None, limit=MAX_BYTES):
    need(path.is_file(), label + ": a regular file is required")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    need(len(raw) <= limit, label + ": input exceeds byte limit")
    digest = hashlib.sha256(raw).hexdigest()
    need(expected is None or digest == expected, label + ": SHA256 mismatch")
    value = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant,
                       parse_float=finite_json_float)
    need(type(value) is dict, label + ": JSON object required")
    return value, {"sha256": digest, "bytes": len(raw)}


def finite(value, label):
    need(type(value) in (int, float), label + ": finite number required, not bool")
    try:
        okay = math.isfinite(value)
    except OverflowError:
        okay = False
    need(okay, label + ": finite number required")
    return value


def ratio(value, label):
    need(type(value) is str and len(value) <= 64 and
         re.fullmatch(r"[0-9]+(?:/[0-9]+|\.[0-9]+)?", value),
         label + ": use an explicit fraction or decimal string")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise ValueError(label + ": invalid ratio") from None
    need(0 < result <= 1, label + ": ratio must be in (0, 1]")
    return result


def rows_by_id(value, label):
    need(type(value) is list and 0 < len(value) <= 100000,
         label + ": require 1..100000 saved rows")
    result = {}
    for row in value:
        need(type(row) is dict and type(row.get("id")) is str and row["id"],
             label + ": every row needs a nonempty string id")
        need(row["id"] not in result, label + ": duplicate row id")
        result[row["id"]] = row
    return result


def resolve_path(path, *, strict=False):
    try:
        return Path(path).resolve(strict=strict)
    except RuntimeError:
        raise ValueError("invalid path: symbolic-link loop") from None


def load_request(request_path, output_path):
    request_path = resolve_path(request_path, strict=True)
    request, request_record = document(request_path, "request", limit=1024 * 1024)
    need(set(request) == {"schema", "scope", "opened", "context", "inputs", "requirements"},
         "request: unexpected or missing fields")
    need(request["schema"] == REQUEST_SCHEMA and request["opened"] is True,
         "request: explicit opened=true declaration required")
    need(request["scope"] in ("calibration", "development"),
         "request: only opened calibration/development is supported")
    need(request["context"] in ("prospective-development", "post-terminal-development"),
         "request: explicit diagnostic context required")
    entries = request["inputs"]
    need(type(entries) is dict and set(entries) == set(INPUTS),
         "request: exactly four explicit inputs required")
    paths = {}
    for label in INPUTS:
        entry = entries[label]
        need(type(entry) is dict and set(entry) == {"path", "sha256"} and
             type(entry["path"]) is str and entry["path"] and
             type(entry["sha256"]) is str and SHA.fullmatch(entry["sha256"]),
             "request: every input needs a path and SHA256")
        paths[label] = resolve_path(request_path.parent / entry["path"])
    need(len(set(paths.values()) | {request_path}) == 5, "request: inputs must be distinct files")
    if output_path is not None:
        destination = resolve_path(output_path)
        for path in (request_path, *paths.values()):
            need(destination != path and path.parent not in destination.parents,
                 "output must be outside every input directory, including the request directory")
        need(not destination.exists(), "output already exists; refusing overwrite")
    docs, records = {}, {"request": request_record}
    docs["design"], records["design"] = document(paths["design"], "design", entries["design"]["sha256"])
    role = "scorer_calibration" if request["scope"] == "calibration" else "development"
    # Check the design role before opening scores or the other evidence files.
    need(docs["design"].get("role") == role, "design: role differs from declared opened scope; blind roles rejected")
    for label in INPUTS[1:]:
        docs[label], records[label] = document(paths[label], label, entries[label]["sha256"])
    return request, docs, records


def validate(request, docs, records):
    design, scores, lock, cal = (docs[k] for k in INPUTS)
    requirements = request["requirements"]
    need(type(requirements) is dict and set(requirements) ==
         {"min_own_rate", "min_engine_rate", "min_samples_per_name_engine"},
         "requirements: explicit rates and minimum sample count required")
    own_rate = ratio(requirements["min_own_rate"], "min_own_rate")
    engine_rate = ratio(requirements["min_engine_rate"], "min_engine_rate")
    minimum = requirements["min_samples_per_name_engine"]
    need(type(minimum) is int and minimum >= 1, "minimum sample count must be a positive integer")
    need(design.get("schema") == "kws-final-ipa-design-v1", "unsupported design schema")
    match = re.fullmatch(r"kws-contrast-pronunciation-(r[0-9]+)-anonymous-v1", str(scores.get("schema")))
    need(match is not None and lock.get("schema") ==
         "kws-contrast-pronunciation-" + match[1] + "-calibration-v1", "score/lock schema mismatch")
    need(scores.get("formal_gate_authority") is False and scores.get("training_authority") is False,
         "scores: non-authoritative saved research evidence required")
    for packet in (scores, lock, cal):
        need(packet.get("role", design["role"]) == design["role"], "evidence role mismatch; blind roles rejected")
    need(type(cal.get("passed")) is bool, "calibration: original passed boolean required")
    for key in ("role", "batch_id", "protocol_sha256", "scorer_sha256", "worker_sha256",
                "source_manifest_sha256", "source_registration_sha256", "anonymous_sha256",
                "design_sha256", "planned_rows", "receipt_count", "counts"):
        need(key in cal and key in lock and type(cal[key]) is type(lock[key]) and cal[key] == lock[key],
             "calibration/lock binding mismatch: " + key)
    need(design.get("training_authority") is False, "design: training_authority must remain false")
    need(all(type(packet.get("batch_id")) is str and packet["batch_id"].strip()
             for packet in (design, lock, cal)), "design/calibration/lock need nonempty batch identities")
    need(design.get("batch_id") == cal["batch_id"] and all(design.get(key) == cal[key]
         for key in ("protocol_sha256", "scorer_sha256", "worker_sha256")), "design metadata binding mismatch")
    history = design.get("historical_pcm_sha256")
    need(type(history) is str and SHA.fullmatch(history) and history == lock.get("historical_pcm_sha256"),
         "design/lock historical commitment mismatch")
    need(cal["design_sha256"] == lock.get("calibration_design_sha256") == records["design"]["sha256"] and
         cal["anonymous_sha256"] == records["scores"]["sha256"], "saved design/score byte binding mismatch")
    need(cal["scorer_sha256"] == scores.get("model_manifest_sha256") == lock.get("scorer") and
         cal["source_manifest_sha256"] == scores.get("manifest_sha256"), "saved scorer/manifest binding mismatch")
    if "upstream_anonymous_sha256" in cal or "upstream_anonymous_sha256" in lock:
        need(cal.get("upstream_anonymous_sha256") == lock.get("upstream_anonymous_sha256") ==
             scores.get("upstream_scores_sha256"), "saved upstream score binding mismatch")
    need(all(type(v) is str and SHA.fullmatch(v) for k, v in cal.items() if k.endswith("_sha256")),
         "calibration: invalid document digest")
    cuts = lock.get("thresholds")
    need(type(cuts) is dict and 0 < len(cuts) <= 64 and all(type(k) is str and
         re.fullmatch(r"[A-Z][A-Z0-9_]{0,31}", k) and k not in ("UNKNOWN", "OTHER") for k in cuts),
         "thresholds: named finite cut table required; no cuts will be synthesized")
    for cut in cuts.values():
        finite(cut, "threshold")
    if "thresholds" in cal:
        need(type(cal["thresholds"]) is dict, "calibration: invalid optional threshold table")
        for cut in cal["thresholds"].values():
            finite(cut, "calibration threshold")
        need(cal["thresholds"] == cuts, "calibration/lock optional threshold table mismatch")
    if "threshold_lock_file_sha256" in cal:
        need(cal["threshold_lock_file_sha256"] == records["thresholds"]["sha256"],
             "calibration/lock optional byte commitment mismatch")
    labels, measures = rows_by_id(design.get("rows"), "design"), rows_by_id(scores.get("rows"), "scores")
    need(set(labels) == set(measures), "design/scores row roster mismatch")
    need(type(scores.get("n")) is int and type(cal["planned_rows"]) is int and
         scores["n"] == cal["planned_rows"] == len(labels), "saved row count mismatch")
    need(type(cal["receipt_count"]) is int and cal["receipt_count"] == 4 * len(labels),
         "saved four-observer receipt count mismatch; receipts themselves are not reverified")
    names = sorted(cuts)
    rows = []
    for ident, label in labels.items():
        obs = measures[ident]
        need(type(label.get("condition_id")) is str and label["condition_id"] and
             type(label.get("engine")) is str and label["engine"], "design: condition and engine required")
        need(all(k in obs for k in ("winner", "open_id", "eligible", "margin", "cut_outcomes")),
             "scores: saved conditional fields required")
        need(obs["winner"] is None or obs["winner"] in names, "scores: unknown winner")
        need(obs["open_id"] is None or type(obs["open_id"]) is str, "scores: invalid open_id")
        need(type(obs["eligible"]) is bool, "scores: eligible must be boolean")
        finite(obs["margin"], "margin")
        outcomes = obs["cut_outcomes"]
        need(type(outcomes) is list and len(outcomes) == 2 and
             all(type(x) is str and x in names + ["UNKNOWN", "OTHER"] for x in outcomes),
             "scores: two saved named/UNKNOWN/OTHER outcomes required")
        winner = obs["winner"]
        if obs["open_id"] is not None or winner is None:
            expected = "OTHER" if obs["open_id"] is not None else "UNKNOWN"
            need(outcomes == [expected, expected], "scores: inconsistent fixed open/unknown route")
            winner = None
        rows.append((label["condition_id"], label["engine"], winner,
                     obs["eligible"], obs["margin"], *outcomes))
    engines = sorted({row[1] for row in rows})
    need(len(engines) <= 64, "too many engines for bounded diagnostic")
    return rows, names, engines, cuts, own_rate, engine_rate, minimum


def ceilings(rows, names, engines):
    """Exact marginal maxima with a shared cut per winner, over all real cuts.

    Start with every eligible row on branch 1, then flip equal-margin rows
    together to branch 0. Ineligible rows stay on branch 0. No threshold table
    or witness cut is returned. Marginal maxima need not be jointly attainable.
    """
    keys = [(None, name) for name in names] + [(engine, name) for engine in engines for name in names]
    index = {key: i for i, key in enumerate(keys)}
    unrestricted, safe = [0] * len(keys), [0] * len(keys)
    impossible = []
    groups = {name: [] for name in names}
    for row in rows:
        if row[2] is not None:
            groups[row[2]].append(row)
    for winner, group in groups.items():
        current, best, safe_best = [0] * len(keys), [0] * len(keys), [0] * len(keys)
        wrong, has_safe = 0, False

        def change(row, outcome, sign):
            truth, engine = row[:2]
            if outcome == truth and truth in names:
                current[index[None, truth]] += sign
                current[index[engine, truth]] += sign
            return sign if outcome in names and outcome != truth else 0

        def record():
            for i, value in enumerate(current):
                best[i] = max(best[i], value)
                if wrong == 0:
                    safe_best[i] = max(safe_best[i], value)

        for row in group:
            wrong += change(row, row[6] if row[3] else row[5], 1)
        record()
        has_safe = wrong == 0
        events = sorted((row for row in group if row[3]), key=lambda row: row[4])
        for _, tied in groupby(events, key=lambda row: row[4]):
            for row in tied:
                wrong += change(row, row[6], -1) + change(row, row[5], 1)
            record()
            has_safe |= wrong == 0
        if not has_safe:
            impossible.append(winner)
        unrestricted = [a + b for a, b in zip(unrestricted, best)]
        safe = [a + b for a, b in zip(safe, safe_best)]
    return dict(zip(keys, unrestricted)), (dict(zip(keys, safe)) if not impossible else None), impossible


def audit(request_path, output_path=None):
    request, docs, records = load_request(request_path, output_path)
    rows, names, engines, cuts, own_rate, engine_rate, minimum = validate(request, docs, records)
    selected, denominator, wrong, decisions = Counter(), Counter(), Counter(), Counter()
    for truth, engine, winner, eligible, margin, rejected, accepted in rows:
        actual = accepted if winner is not None and eligible and margin >= cuts[winner] else rejected
        decisions[actual] += 1
        if truth in names:
            denominator[None, truth] += 1
            denominator[engine, truth] += 1
            if actual == truth:
                selected[None, truth] += 1
                selected[engine, truth] += 1
        if actual in names and actual != truth:
            wrong[actual] += 1
    counts = docs["calibration"]["counts"]
    need(type(counts) is dict and set(counts) ==
         {"engine_support", "worst_engine_support", "zero_false_combinations"}, "unsupported calibration counts")
    engine_support = {engine: sum(selected[engine, name] for name in names) for engine in engines}
    need(type(counts["engine_support"]) is dict and all(type(n) is int for n in counts["engine_support"].values()) and
         counts["engine_support"] == engine_support and type(counts["worst_engine_support"]) is int and
         counts["worst_engine_support"] == min(engine_support.values()), "saved aggregate support disagrees with locked conditional readback")
    need(type(counts["zero_false_combinations"]) is int and counts["zero_false_combinations"] >= 0,
         "invalid aggregate combination count")
    upper, safe, impossible = ceilings(rows, names, engines)
    support_gaps, coverage_gaps, necessary_failures, per_name = [], [], [], {}
    for name in names:
        cells = {}
        for engine in (None, *engines):
            key = engine, name
            total = denominator[key]
            rate = own_rate if engine is None else engine_rate
            required = (total * rate.numerator + rate.denominator - 1) // rate.denominator
            cell = {"denominator": total, "required": required, "selected_support": selected[key],
                    "all_real_cuts_upper_bound": upper[key],
                    "zero_wrong_named_upper_bound": safe[key] if safe is not None else None}
            cells[engine] = cell
            entry = {"name": name, "engine": engine}
            if engine is not None and total < minimum:
                coverage_gaps.append(entry)
            if selected[key] < required:
                support_gaps.append(entry)
            if upper[key] < required or safe is not None and safe[key] < required:
                necessary_failures.append(entry)
        per_name[name] = {"overall": cells.pop(None), "by_engine": cells}
    necessary_failed = bool(impossible or necessary_failures)
    assessment = ("necessary_condition_failed" if necessary_failed else
                  "insufficient_data" if coverage_gaps else "not_ruled_out_by_individual_ceilings")
    findings = bool(support_gaps or coverage_gaps or wrong or necessary_failed)
    evidence_class = ("prospective-diagnostic" if request["context"] == "prospective-development"
                      else "post-terminal-development-diagnostic")
    return {"schema": REPORT_SCHEMA, "evidence_class": evidence_class,
            "tool_purpose": "prospective calibration feasibility audit; no scientific gate reassessment",
            "context": request["context"], "scope": request["scope"], "inputs": records,
            "opened_scope_assurance": "caller-declared; SHA binds bytes, not secrecy or renamed-input history",
            "reported_aggregate_calibration_passed": docs["calibration"]["passed"],
            "aggregate_pass_masks_support_gap": docs["calibration"]["passed"] and bool(support_gaps or coverage_gaps),
            "requirements": {"min_own_rate": str(own_rate), "min_engine_rate": str(engine_rate),
                             "min_samples_per_name_engine": minimum},
            "rows": len(rows), "per_name": per_name, "selected_named_false_accepts": dict(wrong),
            "selected_decisions": dict(sorted(decisions.items())), "selected_support_gaps": support_gaps,
            "insufficient_name_engine_coverage": coverage_gaps, "necessary_condition_failures": necessary_failures,
            "zero_wrong_named_table_exists": not impossible, "winner_groups_without_zero_error_choice": impossible,
            "individual_ceiling_assessment": assessment, "has_diagnostic_findings": findings,
            "threshold_domain": "all real cuts, shared by saved winner; equal-margin rows switch together",
            "joint_feasibility": "not established by separate marginal upper bounds; no joint search performed",
            "saved_decision_fields_used": False, "threshold_selection_performed": False,
            "original_scientific_results_modified": False, "formal_gate_authority": False,
            "intake_authority": False, "training_authority": False, "new_model_calls": 0, "new_scorer_calls": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="new report outside all input directories; default stdout only")
    parser.add_argument("--fail-on-findings", action="store_true", help="exit 1 for diagnostic findings, never scientific FAIL")
    args = parser.parse_args(argv)
    try:
        result = audit(args.request, args.output)
        raw = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(raw)
        sys.stdout.write(raw)
        return 1 if args.fail_on_findings and result["has_diagnostic_findings"] else 0
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as error:
        print("calibration feasibility audit: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
