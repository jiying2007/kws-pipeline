"""Score sealed SSC305 room-replay callback traces against a separately pinned V7 plan."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sys
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "eval"))
from score_events import match_keyword_events, percentile
from qualification_common import finite, json_int, load_json
from runtime_soak_contract import require_cpu_contract, validate_runtime_soak
from score_target_dut_qualification import (
    require_bundle_file,
    require_sha256,
    require_text,
    sha256_file,
)
from v7_ctc_scored import DECODER, point_parameters
from v7_device_binding import CANDIDATES, RECORD, SAMPLE_LIMIT
from v7_device_binding_scored import RECORD as SCORED_RECORD

WORDS = tuple(CANDIDATES)
DISTANCES = (1, 3, 5)
STATES = ("stationary", "walking", "turning", "docking")
MS = 1_000_000
LOW, HIGH = -100 * MS, 750 * MS
SCHEMAS = {
    "ssc305-v7-room-plan-v1": (
        "ssc305-v7-callback-evidence-v1", "ssc305-v7-callback-readback-v1"
    ),
    "ssc305-v7-room-plan-v2": (
        "ssc305-v7-callback-evidence-v2", "ssc305-v7-callback-readback-v2"
    ),
}
SCORED_PLAN = "ssc305-v7-room-plan-v2"


def require(test, message):
    if not test:
        raise ValueError(message)


def checked_file(root, item):
    path = require_bundle_file(root, item["path"])
    require(
        sha256_file(path) == require_sha256(item["sha256"], "artifact digest"),
        "artifact digest mismatch",
    )
    return path


def json_lines(file):
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            require(isinstance(row, dict), "expected a JSON object in trace")
            yield row


def validate_plan(plan):
    require(plan["schema"] in SCHEMAS, "invalid plan schema")
    setup = plan["setup"]
    require(setup["soc"] == "SSC305", "G6 physical target must be SSC305")
    for name in ("board_id", "board_revision", "product_load", "hardware_stratum"):
        require_text(setup[name], name)
    for name in ("frontend_sha256", "firmware_sha256"):
        require_sha256(setup[name], name)
    json_int(setup["sample_rate_hz"], "product sample rate", 1)
    require(
        set(plan["binding_sha256"]) == set(WORDS), "two frozen G5 bindings required"
    )
    for word in WORDS:
        require_sha256(plan["binding_sha256"][word], "G5 binding")
    bearings = [json_int(x, "bearing degrees", 0, 359) for x in plan["bearings_deg"]]
    require(len(bearings) == len(set(bearings)) == 4, "four distinct bearings required")
    cases = plan["cases"]
    expected = set(itertools.product(WORDS, DISTANCES, bearings, STATES, (1, 2)))
    actual = []
    for r in cases:
        require_text(r["id"], "trial ID")
        require_text(r["room"], "room")
        require_sha256(r["mother_sha256"], "source mother")
        finite(r["background_db"], "background dB")
        require(type(r["device_playback"]) is bool, "device playback state")
        actual.append(
            (
                r["word"],
                json_int(r["distance_m"], "distance"),
                json_int(r["bearing_deg"], "bearing"),
                r["state"],
                json_int(r["repeat"], "repeat"),
            )
        )
    universe = {r["id"]: r for r in cases}
    require(
        len(universe) == len(actual) == 192 and set(actual) == expected,
        "incomplete or repeated 192-cell physical design",
    )
    return universe


def validate_binding(root, entry, plan, word):
    json_int(entry["startup_status"], "G5 device-start return", 0, 0)
    artifact = entry["binding"]
    require(
        artifact["sha256"]
        == plan["binding_sha256"][word]
        == entry["loaded_binding_sha256"],
        "loaded G5 binding differs from plan",
    )
    data = checked_file(root, artifact).read_bytes()
    scored = plan["schema"] == SCORED_PLAN
    point = None
    if scored:
        require(len(data) == SCORED_RECORD.size, "invalid scored G5 record length")
        magic, ident, low, high, cooldown, threshold, margin, pack, frontend, firmware = (
            SCORED_RECORD.unpack(data)
        )
        require(
            magic == b"KWV7S001" and ident == CANDIDATES[word][1],
            "invalid scored record magic or candidate",
        )
        point = {
            "decoder": DECODER,
            "min_window_frames": low,
            "max_window_frames": high,
            "cooldown_samples": cooldown,
            "score_threshold": threshold,
            "min_complete_margin": margin,
        }
        point_parameters(point)
    else:
        require(len(data) == RECORD.size, "invalid G5 record length")
        magic, ident, gap, cooldown, pack, frontend, firmware = RECORD.unpack(data)
        require(
            magic == b"KWV7BND1"
            and ident == CANDIDATES[word][1]
            and 0 < gap <= SAMPLE_LIMIT
            and cooldown <= SAMPLE_LIMIT,
            "invalid candidate or working point",
        )
    require(
        pack.decode() == require_sha256(entry["loaded_pack_sha256"], "loaded pack")
        and frontend.decode() == plan["setup"]["frontend_sha256"]
        and firmware.decode() == plan["setup"]["firmware_sha256"],
        "runtime tuple differs from frozen G5 binding",
    )
    return pack.decode(), point


def measure_trial(row, word, target):
    # One source utterance per acquisition. All callbacks in its observation interval are retained.
    start = json_int(row["start_ns"], "recording start")
    end = json_int(row["source_end_ns"], "measured source word end")
    stop = json_int(row["stop_ns"], "recording stop")
    require(
        start <= end + LOW and stop >= end + HIGH,
        "observation interval truncates the fixed window",
    )
    require(
        row["alignment"] in ("gpio", "loopback")
        and bool(require_text(row["clock_id"], "monotonic capture clock")),
        "missing synchronized source edge",
    )
    offsets = []
    for index, cb in enumerate(row["callbacks"]):
        timestamp = json_int(cb["callback_ns"], "observed board callback", start, stop)
        require(
            cb["clock_id"] == row["clock_id"]
            and json_int(cb["sequence"], "callback sequence") == index
            and json_int(cb["keyword_id"], "callback word ID") == CANDIDATES[word][1],
            "unbound callback clock, sequence or candidate",
        )
        offsets.append(timestamp - end)
    require(offsets == sorted(offsets), "callback time regressed")
    inside = [delta for delta in offsets if LOW <= delta <= HIGH]
    positive = word == target
    detections = [
        (i, {"time_s": delta / 1_000_000_000}) for i, delta in enumerate(offsets)
    ]
    events = [(0, {"start_s": 0, "end_s": 0})] if positive else []
    matches = match_keyword_events(events, detections, 0.100, 0.750)
    accepted = offsets[matches[0][1]] if matches else None
    return {
        "latency_ns": accepted,
        "misses": int(positive and accepted is None),
        "early": sum(t < 0 for t in offsets),
        "too_early": sum(t < LOW for t in offsets),
        "late": sum(t > HIGH for t in offsets),
        "duplicates": max(0, len(inside) - 1),
        "wrong_word_in_window": len(inside) if not positive else 0,
        "wrong_word_callbacks": len(offsets) if not positive else 0,
        "callbacks": len(offsets),
    }


def summarize(rows):
    latencies = sorted(r["latency_ns"] for r in rows if r["latency_ns"] is not None)
    n = len(latencies)
    misses = sum(r["misses"] for r in rows)
    planned = n + misses
    require(
        planned == 32, "each candidate and distance requires all 32 target attempts"
    )

    def latency(p):
        return percentile(latencies, p / 100) / MS if n else None

    stats = {
        k: sum(r[k] for r in rows)
        for k in (
            "misses",
            "early",
            "too_early",
            "late",
            "duplicates",
            "wrong_word_callbacks",
            "wrong_word_in_window",
            "callbacks",
        )
    }
    return {
        **stats,
        "planned": planned,
        "matched": n,
        "non_target_attempts": len(rows) - planned,
        "effective_rate": n / planned,
        "p50_ms": latency(50),
        "p95_ms": latency(95),
        "p99_ms": latency(99),
        "target_metrics_pass": n * 10 >= planned * 9
        and latency(95) is not None
        and latency(95) <= 500,
    }


def resources(root, item, budget, setup, *, binding_sha256=None):
    paced = binding_sha256 is not None
    require(
        item["setup"] == setup
        and item["runtime_soak"]["session_id"]
        == item["blocks"]["session_id"]
        == require_text(item["session_id"], "soak session"),
        "unbound resource session or product load",
    )
    require_cpu_contract(budget, "G0 budget")
    limits = budget["limits"]
    raw_soak = load_json(checked_file(root, item["runtime_soak"]))
    require(
        raw_soak.get("session_id") == item["session_id"],
        "different raw CPU/RSS session",
    )
    measured = validate_runtime_soak(raw_soak, require_temperature=False)
    cpu = finite(limits["max_cpu_percent"], "CPU budget", 0)
    rss = finite(limits["max_peak_rss_kib"], "RSS budget", 0)
    longest = json_int(limits["max_block_ns"], "G0 maximum block time", 1)
    hours = finite(limits["min_soak_hours"], "G0 minimum soak duration", 0)
    require(min(cpu, rss, hours) > 0, "positive G0 limits required")
    peak = dropped = resets = overdue = frames = blocks = 0
    rate = setup["sample_rate_hz"]
    clock = require_text(item["blocks"]["clock_id"], "block clock") if paced else None
    last_ready = previous_complete = -1
    first_ready = first_frames = None
    cadence_violations = 0
    drain_ack = None
    if paced:
        ref = item.get("producer_seal")
        require(isinstance(ref, dict), "missing independent producer seal")
        producer = load_json(checked_file(root, ref))
        require(
            producer.get("schema") == "ssc305-v7-producer-seal-v1"
            and producer.get("session_id") == item["session_id"]
            and producer.get("clock_id") == clock,
            "producer seal belongs to a different session or clock",
        )
        capture_epoch = json_int(producer.get("capture_epoch"), "producer capture epoch")
        produced_blocks = json_int(producer.get("produced_blocks"), "produced blocks", 1)
        produced_frames = json_int(producer.get("produced_frames"), "produced frames", 1)
        require(type(producer.get("loss_seen")) is bool, "missing producer loss flag")
        window = raw_soak.get("monotonic_window")
        require(
            isinstance(window, dict) and window.get("clock_id") == clock,
            "CPU and audio journals need the same monotonic clock",
        )
        soak_start = json_int(window.get("start_ns"), "soak start timestamp")
        soak_stop = json_int(window.get("stop_ns"), "soak stop timestamp")
        require(
            soak_stop > soak_start
            and abs(soak_stop - soak_start - round(measured["wall_seconds"] * 1e9)) <= 1,
            "CPU elapsed duration disagrees with the monotonic soak window",
        )
        if "drain" in raw_soak:
            drain = raw_soak["drain"]
            require(isinstance(drain, dict) and drain.get("protocol") == "linux-fd-dar-v2",
                    "unsupported scored drain receipt")
            require(json_int(drain.get("ack_pid"), "drain acknowledgement PID", 1)
                    == json_int(raw_soak.get("pid"), "measured process PID", 1)
                    and json_int(raw_soak.get("termination_returncode"), "measured process exit status") == 0,
                    "drain acknowledgement is not bound to the cleanly exited measured process")
            request_ns = json_int(drain.get("request_ns"), "drain request timestamp")
            drain_ack = json_int(drain.get("ack_ns"), "drain acknowledgement timestamp")
            release_ns = json_int(drain.get("release_ns"), "drain release timestamp")
            require(soak_start <= request_ns <= drain_ack <= soak_stop <= release_ns,
                    "drain order disagrees with the monotonic soak window")
        jitter = json_int(limits.get("max_capture_cadence_error_ns"), "G0 cadence error")
        drift = json_int(limits.get("max_capture_clock_drift_ppm"), "G0 capture drift")
        edge = json_int(limits.get("max_soak_edge_ns"), "G0 soak edge")
        require(drift < 1_000_000, "capture drift must be below one million ppm")

    def cadence_ok(span, count):
        nominal = count * 1_000_000_000
        return abs(span * rate - nominal) * 1_000_000 <= (
            jitter * rate * 1_000_000 + nominal * drift
        )

    max_wait = max_ready_to_complete = paced_overdue = 0
    for row in json_lines(checked_file(root, item["blocks"])):
        require(
            row.get("session_id") == item["session_id"], "different raw block session"
        )
        require(
            json_int(row["sequence"], "block sequence") == blocks,
            "missing or repeated realtime block",
        )
        samples = json_int(row["samples"], "actual block frames", 1)
        elapsed = json_int(row["processing_ns"], "actual block time")
        peak = max(peak, elapsed)
        overdue += elapsed * rate > samples * 1_000_000_000
        if paced:
            require(
                json_int(row.get("capture_epoch"), "block capture epoch") == capture_epoch
                and json_int(row.get("first_sample"), "producer block sample index") == frames,
                "producer sample gap or different capture epoch",
            )
            ready = json_int(row["ready_ns"], "producer ready timestamp")
            start = json_int(row["processing_start_ns"], "processing start timestamp")
            complete = json_int(row["processing_complete_ns"], "processing complete timestamp")
            require(
                row.get("clock_id") == clock
                and last_ready < ready <= start <= complete
                and previous_complete <= start
                and complete - start == elapsed,
                "nonmonotone, overlapping or inconsistent paced block clock",
            )
            require(soak_start <= ready and complete <= soak_stop,
                    "audio block lies outside the CPU sampling window")
            require(row.get("loaded_binding_sha256") == binding_sha256,
                    "resource block used a different loaded binding")
            if first_ready is None:
                first_ready, first_frames = ready, samples
            else:
                cadence_violations += not cadence_ok(ready - last_ready, samples)
            wall = complete - ready
            max_wait = max(max_wait, start - ready)
            max_ready_to_complete = max(max_ready_to_complete, wall)
            paced_overdue += wall * rate > samples * 1_000_000_000
            last_ready, previous_complete = ready, complete
        dropped += json_int(row["dropped_samples"], "dropped samples")
        resets += json_int(row["resets"], "resets")
        frames += samples
        blocks += 1
    require(blocks > 0, "empty realtime block journal")
    require(drain_ack is None or previous_complete <= drain_ack, "processing continued after drain acknowledgement")
    metrics = {
        "one_core_cpu_percent": measured["cpu_percent"],
        "peak_rss_kib": measured["rss_kib"],
        "soak_hours": measured["soak_hours"],
        "block_audio_hours": frames / (rate * 3600),
        "blocks": blocks,
        "max_block_ns": peak,
        "deadline_violations": overdue,
        "dropped_samples": dropped,
        "resets": resets,
    }
    checks = {
        "cpu": measured["cpu_percent"] <= cpu,
        "rss": measured["rss_kib"] <= rss,
        "longest_block": peak <= longest,
        "soak": measured["soak_hours"] >= hours and frames >= hours * rate * 3600,
        "continuity": dropped == resets == overdue == 0,
    }
    if paced:
        coverage_ns = last_ready - first_ready
        metrics.update(
            produced_blocks=produced_blocks,
            produced_frames=produced_frames,
            producer_loss_seen=producer["loss_seen"],
            producer_ready_span_ns=coverage_ns,
            producer_cadence_violations=cadence_violations,
            cpu_leading_edge_ns=first_ready - soak_start,
            cpu_trailing_edge_ns=soak_stop - previous_complete,
            max_queue_wait_ns=max_wait,
            max_ready_to_complete_ns=max_ready_to_complete,
            paced_deadline_violations=paced_overdue,
        )
        checks["producer_continuity"] = (
            not producer["loss_seen"] and produced_blocks == blocks and produced_frames == frames
        )
        checks["paced_deadline"] = paced_overdue == 0
        checks["capture_cadence"] = (
            blocks > 1 and cadence_violations == 0 and cadence_ok(coverage_ns, frames - first_frames)
        )
        checks["cpu_audio_window"] = (
            first_ready - soak_start <= edge and soak_stop - previous_complete <= edge
        )
    return {"metrics": metrics, "checks": checks, "passed": all(checks.values())}


def score(plan_path, plan_pin, root, index_pin):
    require(
        sha256_file(plan_path) == require_sha256(plan_pin, "frozen plan"),
        "plan digest mismatch",
    )
    plan = load_json(plan_path)
    cases = validate_plan(plan)
    evidence_schema, report_schema = SCHEMAS[plan["schema"]]
    scored = plan["schema"] == SCORED_PLAN
    evidence_path = require_bundle_file(root, "evidence.json")
    require(
        sha256_file(evidence_path) == require_sha256(index_pin, "sealed capture index"),
        "capture index digest mismatch",
    )
    index = load_json(evidence_path)
    require(
        index["schema"] == evidence_schema
        and index["plan_sha256"] == plan_pin
        and index["setup"] == plan["setup"]
        and set(index["runs"]) == set(WORDS),
        "capture plan, hardware stratum or candidate set differs",
    )
    require(
        index["origin"] in ("physical-device", "synthetic-test-fixture"),
        "unsupported source origin",
    )
    budget = None
    if plan.get("resource_budget_sha256") and index.get("resource_budget"):
        require(
            index["resource_budget"]["sha256"] == plan["resource_budget_sha256"],
            "G0 budget changed",
        )
        budget = load_json(checked_file(root, index["resource_budget"]))
        require(
            budget["schema"] == "ssc305-v7-g0-budget-v1"
            and budget["setup"] == plan["setup"]
            and require_text(budget["bsp_owner"], "G0 BSP owner"),
            "wrong G0 product budget",
        )

    @lru_cache(maxsize=1024)
    def audio(path, pin, channels):
        wav = checked_file(root, {"path": path, "sha256": pin})
        with wave.open(str(wav)) as stream:
            require(
                stream.getnchannels() == channels
                and stream.getsampwidth() == 2
                and stream.getnframes() > 0
                and stream.getcomptype() == "NONE",
                "wrong PCM capture",
            )
            require(
                channels == 2 or stream.getframerate() == 16000,
                "V7 AFE output must be 16 kHz",
            )
            pcm_hash = hashlib.sha256()
            actual = 0
            while block := stream.readframes(32768):
                pcm_hash.update(block)
                actual += len(block)
            require(
                actual == stream.getnframes() * channels * 2, "truncated PCM capture"
            )
            return (pcm_hash.hexdigest(), stream.getnframes(), stream.getframerate())

    sources = {}
    results = {}
    packs = set()
    resource_sessions = set()
    for word in WORDS:
        entry = index["runs"][word]
        pack, point = validate_binding(root, entry, plan, word)
        packs.add(pack)
        seen = set()
        by_distance = {d: [] for d in DISTANCES}
        raw_captures = set()
        for row in json_lines(checked_file(root, entry["trials"])):
            ident = row["case_id"]
            require(ident in cases and ident not in seen, "unknown or repeated trial")
            seen.add(ident)
            case = cases[ident]
            require(
                row["observed"]
                == {
                    k: case[k]
                    for k in (
                        "distance_m",
                        "bearing_deg",
                        "state",
                        "room",
                        "background_db",
                        "device_playback",
                    )
                },
                "physical trial conditions disagree with plan",
            )
            require(
                row["mother_sha256"] == case["mother_sha256"]
                and row["loaded_binding_sha256"] == entry["loaded_binding_sha256"],
                "different source or loaded G5 tuple",
            )
            raw = row["dual_mic"]
            afe = row["afe_output"]
            pair = (
                audio(raw["path"], raw["sha256"], 2),
                audio(afe["path"], afe["sha256"], 1),
            )
            require(
                pair[0] not in raw_captures and sources.setdefault(ident, pair) == pair,
                "reused acquisition or different audio across the two models",
            )
            raw_captures.add(pair[0])
            duration = json_int(row["stop_ns"], "recording stop") - json_int(
                row["start_ns"], "recording start"
            )
            require(
                all(
                    frames * 1_000_000_000 >= duration * rate
                    for _, frames, rate in pair
                ),
                "observation clock exceeds actual recording length",
            )
            by_distance[case["distance_m"]].append(
                measure_trial(row, word, case["word"])
            )
        require(seen == set(cases), "missing physical trial")
        metrics = {str(d): summarize(by_distance[d]) for d in DISTANCES}
        performance = all(metrics[str(d)]["target_metrics_pass"] for d in (3, 5))
        resource = (
            resources(
                root, entry["resources"], budget, plan["setup"],
                binding_sha256=entry["loaded_binding_sha256"] if scored else None,
            )
            if budget and entry.get("resources")
            else None
        )
        if resource is not None:
            session = entry["resources"]["session_id"]
            require(session not in resource_sessions, "resource session reused across candidates")
            resource_sessions.add(session)
        results[word] = {
            "distance_m": metrics,
            "performance_passed": performance,
            "resources": resource,
            "resource_status": (
                "missing_g0_budget"
                if budget is None
                else "missing_device_resource_trace"
                if resource is None
                else "passed"
                if resource["passed"]
                else "failed"
            ),
            "numeric_gate_passed": performance
            and resource is not None
            and resource["passed"],
        }
        if scored:
            results[word]["binding_sha256"] = entry["loaded_binding_sha256"]
            results[word]["working_point"] = point
    require(len(packs) == 2, "candidate-specific model packs must differ")
    return {
        "schema": report_schema,
        "origin": index["origin"],
        "hardware_stratum": plan["setup"]["hardware_stratum"],
        "plan_sha256": plan_pin,
        "evidence_sha256": index_pin,
        "planned_physical_attempts": 192,
        "candidate_replays": 384,
        "room_scope": sorted({r["room"] for r in cases.values()}),
        "candidates": results,
        "candidates_meeting_numeric_gates": sorted(
            word for word in WORDS if results[word]["numeric_gate_passed"]
        ),
        "shipping_approved": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("plan", "bundle", "output"):
        p.add_argument("--" + opt, required=True, type=Path)
    for opt in ("plan-sha256", "evidence-sha256"):
        p.add_argument("--" + opt, required=True)
    args = p.parse_args()
    result = score(args.plan, args.plan_sha256, args.bundle, args.evidence_sha256)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return 0 if result["candidates_meeting_numeric_gates"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, TypeError, OSError, wave.Error) as exc:
        print(f"Invalid V7 callback evidence: {exc}", file=sys.stderr)
        raise SystemExit(2)
