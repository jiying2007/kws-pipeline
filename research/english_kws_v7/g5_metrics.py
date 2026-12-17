"""Recompute V7 G5 working points and synthetic phrase/stream metrics from sealed replay records."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from statistics import median
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from statistical_bounds import poisson_rate_upper
import v7_ctc_scored as scored

TARGETS = ("MERO", "VOSEN")
NEAR = ("MIRO", "NERO", "MEMO", "VOZEN", "BOSEN_S", "BOSEN_Z")
OPEN = ("OPEN_HEY", "OPEN_PLAIN", "HEY", "PARTIAL")
CONDITIONS = (*TARGETS, *NEAR, *OPEN)
SAMPLE_RATE = 16000
RUNTIME_SCOPE_SCHEMA = "english-kws-v7-g5-runtime-scope-v1"
RUNTIME_SCOPE_SHARED = ("runner_sha256", "frontend_sha256", "firmware_sha256")


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def hash_id(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def runtime_scope(plan):
    if "runtime_scope" not in plan:
        return None
    scope = plan["runtime_scope"]
    require(isinstance(scope, dict)
            and set(scope) == {"schema", "model_manifest_sha256", *RUNTIME_SCOPE_SHARED}
            and scope["schema"] == RUNTIME_SCOPE_SCHEMA,
            "invalid G5 runtime scope")
    manifests = scope["model_manifest_sha256"]
    require(isinstance(manifests, dict) and set(manifests) == set(TARGETS)
            and all(hash_id(v) and v != "0"*64 for v in
                    [*(scope[k] for k in RUNTIME_SCOPE_SHARED), *manifests.values()]),
            "invalid G5 runtime identity")
    return scope


def exact_int(value, minimum=0):
    return type(value) is int and value >= minimum


def read_pinned(path, pin):
    raw = path.read_bytes()
    require(hash_id(pin) and hashlib.sha256(raw).hexdigest() == pin, "registered file digest mismatch")
    return json.loads(raw)


def cells(plan, stage):
    families, rounds = (4, 4) if stage == "calibration" else (12, 8)
    rows = plan["phrases"]
    require(len(rows) == families * rounds * len(CONDITIONS), "all planned phrase cells required")
    ids = {r["id"] for r in rows}
    voices = {r["voice_family"] for r in rows}
    require(len(ids) == len(rows) and len(voices) == families, "duplicate trials or voice family")
    shape = Counter((r["voice_family"], r["round"], r["condition"]) for r in rows)
    require(all(shape[f, j, k] == 1 for f in voices for j in range(rounds) for k in CONDITIONS),
            "incomplete or duplicated voice/round/condition crossing")
    for f in voices:
        for j in range(rounds):
            scene = {r["scene"] for r in rows if r["voice_family"] == f and r["round"] == j and r["condition"] in TARGETS}
            require(len(scene) == 1, "target pair must share the registered scene")
    sessions = plan["sessions"]
    require(len({s["id"] for s in sessions}) == len(sessions) > 0 and
            all(hash_id(s["mother_sha256"]) and exact_int(s["samples"], 1) for s in sessions),
            "invalid negative session identity or sample count")
    require(len({s["mother_sha256"] for s in sessions}) == len(sessions), "reused negative mother")
    require(sum(s["samples"] for s in sessions) == (20 if stage == "calibration" else 40) * 3600 * SAMPLE_RATE,
            "wrong independent negative exposure")
    if stage == "locked":
        require(len({r["engine"] for r in rows}) == 1, "one whole held-out locked engine")
        require(len(sessions) == 40 and all(s["samples"] == 3600 * SAMPLE_RATE for s in sessions),
                "forty one-hour locked negative sessions")
    return {r["id"]: r for r in rows}, {s["id"]: s for s in sessions}


def validate_trace(plan, receipts, stage):
    require(plan["stage"] == receipts["stage"] == stage and receipts["design_sha256"] == digest(plan),
            "replay and registered design disagree")
    require(set(plan["packs"]) == set(TARGETS) and all(hash_id(p) for p in plan["packs"].values())
            and len(set(plan["packs"].values())) == 2 and receipts["packs"] == plan["packs"],
            "two independent frozen weights required")
    require(receipts.get("runtime_scope") == runtime_scope(plan),
            "G5 replay runtime scope differs from design")
    phrases, sessions = cells(plan, stage)
    audio = receipts["audio"]
    require(set(audio) == set(phrases), "missing generation outcome")
    utterances = []
    for i, row in audio.items():
        if row["generation"] == "failed":
            require(row.get("pcm_sha256") is None and row.get("acoustic_id") is None, "failed generation has acoustic data")
            continue
        require(row["generation"] == "returned" and hash_id(row["pcm_sha256"]) and
                exact_int(row["samples"], 1) and exact_int(row["word_end_sample"]) and row["word_end_sample"] <= row["samples"]
                and row["acoustic_id"] in (*CONDITIONS, "OTHER", "UNKNOWN") and hash_id(row["phoneme_receipt_sha256"]),
                "missing acoustic support or timing")
        utterances.append(row["pcm_sha256"])
    require(len(utterances) == len(set(utterances)), "duplicate evaluation PCM")
    require(not set(utterances).intersection(s["mother_sha256"] for s in sessions.values()), "phrase/negative reuse")
    return phrases, sessions, audio


def analyze_point(phrases, sessions, audio, point, candidate):
    hits = point["phrases"]
    require(set(hits) == set(phrases), "absent phrase replay")
    fields = ("planned", "generated", "generation_failed", "triggered", "supported", "supported_triggered")
    counts = {k: Counter(dict.fromkeys(fields, 0)) for k in CONDITIONS}
    pair_failures = {}
    delays = []
    for trial_id, design in phrases.items():
        choice = design["condition"]
        row, events = audio[trial_id], hits[trial_id]
        count = counts[choice]
        count["planned"] += 1
        if row["generation"] == "failed":
            require(events is None, "failed generation has an event")
            count["generation_failed"] += 1
            if choice == candidate:
                pair_failures[design["voice_family"], design["round"]] = 1
            continue
        require(isinstance(events, list) and all(exact_int(e) and e <= row["samples"] for e in events)
                and events == sorted(set(events)), "invalid per-phrase sample clock")
        fires = bool(events)
        matched = events
        if point["parameters"].get("decoder") == scored.DECODER and choice == candidate:
            matched = [e for e in events if row["word_end_sample"] - 1600 <= e <= row["word_end_sample"] + 12000]
        effective_fire = bool(matched)
        supported = row["acoustic_id"] == choice
        count["generated"] += 1
        count["triggered"] += int(fires)
        count["supported"] += int(supported)
        count["supported_triggered"] += int(effective_fire and supported)
        if choice == candidate:
            pair_failures[design["voice_family"], design["round"]] = int(not (effective_fire and supported))
            if supported and effective_fire:
                delays.append(matched[0] - row["word_end_sample"])
    negative = point["sessions"]
    require(set(negative) == set(sessions) and all(exact_int(n) for n in negative.values()),
            "missing negative replay or invalid count")
    events = sum(negative.values())
    hours = sum(s["samples"] for s in sessions.values()) / (3600 * SAMPLE_RATE)
    return counts, pair_failures, delays, events, hours


def point_parameters(p):
    if isinstance(p, dict) and "decoder" in p:
        return scored.point_parameters(p)
    require(isinstance(p, dict) and set(p) == {"max_gap_samples", "cooldown_samples"}
            and exact_int(p["max_gap_samples"], 1) and exact_int(p["cooldown_samples"])
            and max(p.values()) <= (1 << 63) - 1, "invalid registered C11 decoder point")
    return p["max_gap_samples"], p["cooldown_samples"]


def working_point_parameters(p):
    if p.get("schema") == scored.POINT_SCHEMA:
        return scored.parameters_from_working_point(p)
    require(p.get("schema") == "english-kws-v7-frozen-working-point-v1", "unknown working-point schema")
    result = {k: p[k] for k in ("max_gap_samples", "cooldown_samples")}
    point_parameters(result)
    return result


def calibrate(plan, receipts):
    phrases, sessions, audio = validate_trace(plan, receipts, "calibration")
    grid = plan["grid"]
    require(grid and len(set(map(point_parameters, grid))) == len(grid), "empty or duplicated working-point grid")
    require(len({p.get("decoder", "legacy-greedy-v1") for p in grid}) == 1,
            "calibration grid cannot mix historical and scored decoder protocols")
    scope = runtime_scope(plan)
    if scope is not None:
        require(grid[0].get("decoder") == scored.DECODER,
                "G5 runtime scope is scored-only")
    wins = {}
    require(set(receipts["replays"]) == set(TARGETS), "two candidate replay sets required")
    for candidate in TARGETS:
        runs = receipts["replays"][candidate]
        require(len(runs) == len(grid), "incomplete grid")
        choices = []
        other = next(c for c in TARGETS if c != candidate)
        for idx, (p, replay) in enumerate(zip(grid, runs)):
            require(replay["parameters"] == p, "changed grid order or settings")
            counts, _, delays, events, hours = analyze_point(phrases, sessions, audio, replay, candidate)
            state = counts[candidate]
            if p.get("decoder") == scored.DECODER:
                # A frozen scored point must meet the registered latency target on CAL.
                if not delays or sorted(delays)[math.ceil(.95 * len(delays)) - 1] > 8000:
                    continue
            if events / hours <= .10 and state["supported"] > 0:
                misses = state["supported"] - state["supported_triggered"]
                # The registered tie order uses the median first-event delay, followed by the grid order.
                delay = median(delays) if delays else math.inf
                choices.append((misses, counts[other]["triggered"], delay, idx))
        if choices:
            idx = min(choices)[-1]
            wins[candidate] = {"schema": scored.POINT_SCHEMA if grid[idx].get("decoder") == scored.DECODER
                               else "english-kws-v7-frozen-working-point-v1",
                               "candidate_id": "hey-" + candidate.lower() + "-v7",
                               "pack_sha256": plan["packs"][candidate], **grid[idx]}
    result = {"stage": "calibration", "ready": set(wins) == set(TARGETS), "working_points": wins,
              "calibration_design_sha256": digest(plan), "calibration_receipts_sha256": digest(receipts)}
    if scope is not None:
        result["runtime_scope"] = scope
    if grid[0].get("decoder") == scored.DECODER:
        # ready means the numeric working point can be replayed; it is not
        # admission of a new CAL/LOCKED corpus or a research qualification.
        result.update(scope="numeric calibration only", source_qualification_status="not_verified",
                      synthetic_research_qualified=False, promotion_allowed=False)
    return result


def paired_interval(left, right):
    require(left.keys() == right.keys() and len(left) == 96, "matched target trials required")
    sums = defaultdict(int)
    for (voice, trial), missed in left.items():
        sums[voice] += missed - right[voice, trial]
    require(len(sums) == 12, "twelve complete paired families required")
    # Exact empirical family bootstrap. Each draw takes an entire family with all eight rounds.
    histogram = Counter(sums.values())
    totals = Counter({0: 1})
    for _ in sums:
        new = Counter()
        for a, n in totals.items():
            for b, m in histogram.items():
                new[a + b] += n * m
        totals = new
    n = sum(totals.values())
    def quantile(numerator):
        cumul = 0
        for delta, mass in sorted(totals.items()):
            cumul += mass
            if cumul * 1000 >= n * numerator:
                return delta / 96
    return {"difference_mero_minus_vosen": sum(sums.values()) / 96,
            "lower_95": quantile(25), "upper_95": quantile(975), "families": len(sums)}


def locked(plan, receipts, cal_plan, cal_receipts):
    lock = calibrate(cal_plan, cal_receipts)
    require(runtime_scope(plan) == lock.get("runtime_scope"),
            "G5 runtime scope changed after calibration")
    require(lock["ready"] and plan["calibration_lock_sha256"] == digest(lock)
            and plan["packs"] == cal_plan["packs"], "frozen calibration must reproduce")
    phrases, sessions, audio = validate_trace(plan, receipts, "locked")
    require(set(plan["packs"]) == set(receipts["replays"]), "locked dual replay")
    for key in ("id", "voice_family", "engine"):
        require({r[key] for r in phrases.values()}.isdisjoint(r[key] for r in cal_plan["phrases"]),
                "calibration and locked phrase reuse")
    req_hashes = {v["pcm_sha256"] for v in audio.values() if v["generation"] == "returned"} | {s["mother_sha256"] for s in sessions.values()}
    cal_hashes = {v["pcm_sha256"] for v in cal_receipts["audio"].values() if v["generation"] == "returned"} | {s["mother_sha256"] for s in cal_plan["sessions"]}
    require(req_hashes.isdisjoint(cal_hashes), "calibration/locked waveform reuse")
    out, failures = {}, {}
    for k in TARGETS:
        recs = receipts["replays"][k]
        require(len(recs) == 1, "one locked point for each candidate")
        replay = recs[0]
        require(point_parameters(replay["parameters"]) ==
                point_parameters(working_point_parameters(lock["working_points"][k])),
                "locked decoder settings changed")
        counts, failures[k], delays, events, hours = analyze_point(phrases, sessions, audio, replay, k)
        own = counts[k];other = next(n for n in TARGETS if n != k)
        concentration = max(replay["sessions"].values()) if sessions else 0
        assumption = receipts["rate_assessment"][k]
        require(assumption["model"] in ("independent_constant_rate", "session_adjusted", "undetermined")
                and hash_id(assumption["review_sha256"]), "rate assessment required")
        poisson = poisson_rate_upper(events, hours, .975)
        upper = poisson if assumption["model"] == "independent_constant_rate" else None
        if assumption["model"] == "session_adjusted":
            interval = assumption["interval"]
            require(digest(interval) == assumption["interval_receipt_sha256"]
                    and interval["model_pack_sha256"] == plan["packs"][k]
                    and interval["lower_tail_alpha"] == .025 and interval["hours"] == hours
                    and interval["model_method_sha256"] == plan["rate_method_sha256"]
                    and interval["session_counts_sha256"] == digest(replay["sessions"]),
                    "session-adjusted interval does not bind this registered estimation method and count series")
            upper = interval["upper_rate_per_hour"]
            require(type(upper) in (int, float) and math.isfinite(upper) and upper >= events / hours,
                    "invalid session-adjusted upper bound")
        eligible = (own["supported"] >= 92 and 10 * (own["supported"] - own["supported_triggered"]) <= own["supported"]
                    and 10 * own["supported_triggered"] >= 9 * own["planned"]
                    and all(20 * counts[n]["triggered"] <= counts[n]["planned"] for n in (*NEAR, other)))
        scored_point = replay["parameters"].get("decoder") == scored.DECODER
        latency = None
        if scored_point:
            ordered = sorted(delays)
            latency = {"matched_supported_targets": len(ordered),
                       "unmatched_or_unsupported_planned_targets": own["planned"] - len(ordered),
                       "matching_window_samples": [-1600, 12000],
                       **{name: ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else None
                          for name, q in (("p50_samples", .50), ("p95_samples", .95), ("p99_samples", .99))}}
            eligible = eligible and bool(ordered) and latency["p95_samples"] <= 8000
        verdict = "failed" if not eligible or (upper is not None and upper > .10) else ("insufficient" if upper is None else "qualified")
        out[k] = {"verdict": verdict, "counts_by_condition": counts, "negative_events": events, "negative_hours": hours,
                  "events_by_session": replay["sessions"], "max_events_one_session": concentration, "rate_assessment": assumption,
                  "supported_target_misses": own["supported"] - own["supported_triggered"],
                  "raw_planned_target_trigger_rate": own["triggered"] / own["planned"],
                  "effective_planned_target_trigger_rate": own["supported_triggered"] / own["planned"],
                  "supported_miss_rate": 1 - own["supported_triggered"] / own["supported"] if own["supported"] else None,
                  "poisson_upper_if_applicable": poisson, "applicable_upper_rate_per_hour": upper}
        if scored_point:
            out[k]["matched_latency"] = latency
    interval = paired_interval(failures["MERO"], failures["VOSEN"])
    grades = {k: out[k]["verdict"] for k in TARGETS}
    if all(v == "qualified" for v in grades.values()):
        result = "VOSEN" if interval["lower_95"] > .03 else ("MERO" if interval["upper_95"] < -.03 else "no_difference_established")
    elif "insufficient" in grades.values():
        result = "insufficient"
    else:
        qualified = [k for k in TARGETS if grades[k] == "qualified"]
        result = "only_" + qualified[0] if qualified else "neither_qualified"
    report = {"stage": "locked", "scope": "statistical readback of externally sealed synthetic replay evidence",
              "candidates": out, "paired_failure_interval": interval, "comparison": result,
              "working_point_lock_sha256": digest(lock), "locked_design_sha256": digest(plan),
              "locked_receipts_sha256": digest(receipts)}
    if all(lock["working_points"][k]["schema"] == scored.POINT_SCHEMA for k in TARGETS):
        # The new acoustic-source and whole-mother negative exposure admission
        # contract is not implemented in this scorer. Hash-shaped caller fields
        # and caller-supplied passed=true flags cannot fill that gap. Preserve
        # measured numerics, but fail closed before issuing any qualification.
        for candidate in out.values():
            numeric = candidate["verdict"]
            candidate["numeric_verdict"] = "passed" if numeric == "qualified" else numeric
            candidate["verdict"] = "failed" if numeric == "failed" else "insufficient"
            candidate["qualification_reason"] = "source_qualification_missing"
        numeric_comparison = ("neither_numeric_passed" if result == "neither_qualified" else
                              result + "_numeric_passed" if result.startswith("only_") else result)
        report.update(scope="unqualified numeric readback of scored synthetic replay evidence",
                      comparison="insufficient", numeric_comparison=numeric_comparison,
                      qualification_status="insufficient", qualification_reason="source_qualification_missing",
                      missing_qualification_evidence=["independently_frozen_cal_locked_source_release",
                                                     "whole_mother_non_target_admission",
                                                     "preregistered_scene_exposure"],
                      synthetic_research_qualified=False, promotion_allowed=False)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibration", "locked"))
    for name in ("design", "receipts", "calibration-design", "calibration-receipts"):
        p.add_argument("--" + name, type=Path)
        p.add_argument("--" + name + "-sha256")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    names = ["design", "receipts"]
    if a.stage == "locked":
        names.extend(("calibration_design", "calibration_receipts"))
    docs = []
    for name in names:
        path = getattr(a, name)
        require(path is not None, "missing pinned " + name)
        docs.append(read_pinned(path, getattr(a, name + "_sha256")))
    report = calibrate(*docs) if a.stage == "calibration" else locked(*docs)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
