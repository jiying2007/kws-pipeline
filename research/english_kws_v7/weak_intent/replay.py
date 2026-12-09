"""Actual C11 weak-intent replay with independent, once-only held-out readout."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from research.english_kws_v7.weak_intent import protocol as p
from research.english_kws_v7 import v7_ctc_scored as scored


def compile_runner(output):
    output = Path(output)
    p.need(not output.exists(), "NEW_NATIVE_RUNNER_REQUIRED")
    compiler = shutil.which("gcc")
    p.need(compiler is not None, "ACTUAL_C11_COMPILER_REQUIRED")
    sources = [HERE / "v7_weak_scored_replay.c"] + [HERE.parent / name for name in
               ("v7_ctc.c", "v7_kws_stream.c", "v7_ctc_scored.c", "v7_kws_scored.c")]
    command = [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
               "-fno-fast-math", *map(str, sources), "-lm", "-o", str(output)]
    subprocess.run(command, capture_output=True, check=True, timeout=120)
    version = subprocess.run([compiler, "--version"], capture_output=True, check=True, timeout=10).stdout.decode().splitlines()[0]
    return {"runner_sha256": p.file_sha(output), "compiler_sha256": p.file_sha(compiler),
            "compiler_version": version, "command": command,
            "source_sha256": {s.relative_to(ROOT).as_posix(): p.file_sha(s) for s in sources}}


def run_native(runner, pack, pcm_path, candidate, point, output, timeout=120):
    p.need(candidate in p.CANDIDATES, "NATIVE_CANDIDATE")
    scored.point_parameters(point)
    output = Path(output)
    output.mkdir(exist_ok=False)
    logits, frames, events = (output / n for n in ("logits.f32", "frames.tsv", "events.tsv"))
    command = [str(Path(runner).resolve()), str(Path(pack).resolve()), str(Path(pcm_path).resolve()),
               str(p.CANDIDATES[candidate]), str(point["min_window_frames"]), str(point["max_window_frames"]),
               str(point["cooldown_samples"]), str(point["score_threshold"]), str(point["min_complete_margin"]),
               str(logits.resolve()), str(frames.resolve()), str(events.resolve())]
    p.write_once(output / "STARTED.json", {"schema": "kws-weak-native-replay-started-v1", "command": command,
                 "runner_sha256": p.file_sha(runner), "pack_sha256": p.file_sha(pack),
                 "pcm_sha256": p.file_sha(pcm_path), "candidate": candidate, "working_point": point,
                 "promotion_allowed": False})
    began = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout, check=True)
        (output / "stdout.txt").write_bytes(result.stdout)
        (output / "stderr.txt").write_bytes(result.stderr)
        record = {"schema": "kws-weak-native-replay-returned-v1", "status": "RETURNED",
                  "elapsed_seconds": time.monotonic() - began, "native_forward_calls": 1,
                  "started_sha256": p.file_sha(output / "STARTED.json"),
                  "files": {file.name: p.file_sha(file) for file in (logits, frames, events)}}
        p.write_once(output / "RETURNED.json", record)
        return logits, frames, events, record
    except BaseException as exc:
        for filename, field in (("stdout.txt", "stdout"), ("stderr.txt", "stderr")):
            content = getattr(exc, field, None)
            if content is not None:
                (output / filename).write_bytes(content if isinstance(content, bytes) else str(content).encode())
        p.write_once(output / "FAILED.json", {"status": "FAILED_NO_RETRY", "error_type": type(exc).__name__,
                                              "error": str(exc), "native_forward_attempts": 1})
        raise


def read_native(logits_path, frames_path, events_path, pcm_samples, candidate, point, np,
                check_decoder=True):
    logits = np.fromfile(logits_path, dtype="<f4")
    expected_frames = 1 + (pcm_samples - 512) // 160
    p.need(logits.size == expected_frames * 4 and np.isfinite(logits).all(), "REAL_NATIVE_FRAME_GEOMETRY")
    logits = logits.reshape(-1, 4)
    frame_rows = []
    for line in Path(frames_path).read_text().splitlines():
        items = line.split("\t")
        p.need(len(items) == 9, "NATIVE_FRAME_RECORD")
        row = [int(items[0]), int(items[1]), int(items[2]), float(items[3]), float(items[4]),
               int(items[5]), int(items[6]), int(items[7]), int(items[8])]
        p.need(all(math.isfinite(x) for x in row), "FINITE_NATIVE_SCORES")
        frame_rows.append(row)
    p.need(len(frame_rows) == expected_frames, "NATIVE_LOGITS_AND_FRAME_COUNT")
    native_events = []
    for line in Path(events_path).read_text().splitlines():
        items = line.split("\t")
        p.need(len(items) == 7, "NATIVE_EVENT_RECORD")
        native_events.append([int(items[0]), int(items[1]), int(items[2]), float(items[3]),
                              float(items[4]), int(items[5]), int(items[6])])
    recomputed_events = []
    decoder = scored.Decoder(point, p.CANDIDATES[candidate]) if check_decoder else None
    for index, row in enumerate(frame_rows):
        frame, clock, available, score, margin, window, first, detected, keyword = row
        p.need(frame == index and clock == 512 + 160 * index and clock <= pcm_samples
               and available in (0, 1) and detected in (0, 1), "NATIVE_SAMPLE_CLOCK")
        if decoder:
            expected = decoder.push(logits[index].tolist(), clock)
            fields = ("score_available", "window_frames", "window_first_frame_sample", "detected", "keyword_id")
            p.need([available, window, first, detected, keyword] == [expected[k] for k in fields], "ACTUAL_C11_PYTHON_DECODER_STATE_PARITY")
            p.need(math.isclose(score, expected["score"], abs_tol=1e-9, rel_tol=1e-8)
                   and math.isclose(margin, expected["complete_margin"], abs_tol=1e-9, rel_tol=1e-8),
                   "ACTUAL_C11_PYTHON_DECODER_NUMERIC_PARITY")
        if detected:
            p.need(keyword == p.CANDIDATES[candidate], "NATIVE_EVENT_CANDIDATE")
            recomputed_events.append([keyword, frame, clock, score, margin, window, first])
    p.need(native_events == recomputed_events, "ACTUAL_NATIVE_CALLBACKS_DIFFER_FROM_FRAMES")
    scores = [r[3] for r in frame_rows if r[2]]
    return logits, {"native_frames": expected_frames, "native_events": native_events,
                    "event_samples": [r[2] for r in native_events],
                    "score_frames": len(scores), "maximum_complete_score": max(scores) if scores else None,
                    "median_complete_score": float(np.median(scores)) if scores else None,
                    "python_c11_decoder_parity": check_decoder}


def validate_model(directory, manifest_sha, protocol_sha, corpus_sha, protocol=None):
    root = Path(directory)
    protocol = {} if protocol is None else protocol
    manifest = p.pinned(root / "MODEL_MANIFEST.json", manifest_sha)
    p.need(manifest.get("schema") == p.model_schema(protocol) and manifest.get("candidate") in p.CANDIDATES
           and manifest.get("arm") == protocol.get("arm", p.ARM) and manifest.get("source_qualification_id") is None
           and manifest.get("synthetic_research_qualified") is False and manifest.get("human_gold") is False
           and manifest.get("promotion_allowed") is False and manifest.get("speech_evidence_status") == "UNKNOWN",
           "W1_MODEL_IDENTITY_NOT_QUALIFIED")
    candidate = manifest["candidate"]
    p.need(manifest.get("keyword_id") == p.CANDIDATES[candidate]
           and manifest.get("candidate_id") == p.candidate_id(protocol, candidate)
           and manifest.get("seed") == p.SEEDS[candidate] and manifest.get("pack_bytes") == 216960,
           "W1_CANDIDATE_IDENTITY_MISMATCH")
    p.need(manifest.get("training_protocol_sha256") == protocol_sha and manifest.get("corpus_sha256") == corpus_sha
           and manifest.get("selected_checkpoint_step") == 2048 and manifest.get("actual_optimizer_updates") == 2048
           and manifest.get("holdout_pcm_opened") is False, "ACTUAL_FROZEN_W1_FIT_REQUIRED")
    if p.is_recovery(protocol):
        p.need(all(manifest.get(k) == v for k, v in p.recovery_identity(protocol).items())
               and p.pinned(root / "TRAINING_PROTOCOL.json", protocol_sha) == protocol,
               "ACTUAL_W1R_SOURCE_AND_TRAINING_IDENTITIES")
    for field, name in (("checkpoint_sha256", "candidate.pt"), ("npz_sha256", "candidate.npz"),
                        ("pack_sha256", "candidate.kwv7"), ("export_parity_sha256", "EXPORT_PARITY.json"),
                        ("training_trace_sha256", "TRAINING_TRACE.json")):
        p.need(p.file_sha(root / name) == manifest[field], "ACTUAL_MODEL_ARTIFACT_CHANGED")
    pack = (root / "candidate.kwv7").read_bytes()
    p.need(len(pack) == 216960 and pack[:16] == struct.pack("<8sII", b"KWSV7C01", 1, 54236), "REAL_C11_PACK")
    parity = p.read_json(root / "EXPORT_PARITY.json")
    p.need(parity.get("passed") is True and parity.get("native_forwards_completed") == 96
           and parity.get("compared_frames", 0) > 0 and parity.get("atol") == .0002 and parity.get("rtol") == .0002,
           "ACTUAL_TRAIN_C11_PARITY_REQUIRED")
    build = p.read_json(root / "NATIVE_BUILD.json")
    p.need(build == parity.get("native_build") and p.file_sha(root / "native-runner") == build["runner_sha256"],
           "ACTUAL_PARITY_RUNNER_REQUIRED")
    native_rows = parity.get("rows")
    p.need(type(native_rows) is list and len(native_rows) == 96 and
           len({r["row_id"] for r in native_rows}) == 96, "ALL_ORIGINAL_PARITY_ROWS_REQUIRED")
    compared = 0
    for row in native_rows:
        trial = p.relative_path(root / "native-train-parity", row["row_id"])
        native = p.pinned(trial / "RETURNED.json", row["native_return_sha256"])
        started = p.pinned(trial / "STARTED.json", native["started_sha256"])
        p.need(native.get("schema") == "kws-weak-native-replay-returned-v1" and native.get("status") == "RETURNED"
               and native.get("native_forward_calls") == 1 and started.get("pack_sha256") == manifest["pack_sha256"]
               and started.get("runner_sha256") == build["runner_sha256"] and started.get("candidate") == candidate
               and started.get("working_point") == p.POINT and started.get("pcm_sha256") == row["pcm_sha256"],
               "ORIGINAL_NATIVE_PARITY_CHAIN")
        pcm = trial.parent / (row["row_id"] + ".pcm")
        p.need(p.file_sha(pcm) == row["pcm_sha256"] and pcm.stat().st_size % 2 == 0,
               "ORIGINAL_NATIVE_PARITY_PCM_REQUIRED")
        frames = 1 + (pcm.stat().st_size // 2 - 512) // 160
        p.need(type(row.get("frames")) is int and row["frames"] == frames and row.get("allclose") is True,
               "ORIGINAL_PARITY_FRAME_COUNT")
        p.need(set(native.get("files", {})) == {"logits.f32", "frames.tsv", "events.tsv"}, "ORIGINAL_NATIVE_OUTPUT_INVENTORY")
        for name, sha in native["files"].items():
            p.need(p.file_sha(trial / name) == sha, "ORIGINAL_NATIVE_PARITY_OUTPUT_CHANGED")
        p.need((trial / "logits.f32").stat().st_size == frames * 16, "ORIGINAL_NATIVE_LOGIT_GEOMETRY")
        compared += frames
    p.need(compared == parity["compared_frames"], "ORIGINAL_PARITY_TOTAL_FRAMES")
    returned = p.read_json(root / "RETURNED.json")
    p.need(returned.get("status") == "WEAK_INTENT_FIT_COMPLETE_NOT_QUALIFIED"
           and returned.get("model_manifest_sha256") == manifest_sha
           and returned.get("counts", {}).get("actual_optimizer_updates") == 2048, "COMPLETED_W1_TRAINING_REQUIRED")
    expected_counts = {"weak_positive_intent": 2048, "procedural_non_speech": 2048,
                       "unlabeled_speech": 4096, "export_parity": 96}
    execution = returned["counts"]
    p.need(execution.get("attempted_forwards") == expected_counts
           and execution.get("completed_forwards") == expected_counts
           and execution.get("native_forwards_attempted") == execution.get("native_forwards_completed") == 96
           and execution.get("unlabeled_speech_blank_loss_calls") == 0 and execution.get("holdout_model_forwards") == 0,
           "ACTUAL_COMPLETE_FORWARD_ACCOUNTING_REQUIRED")
    ledger = p.pinned(manifest["fit_ledger_path"], manifest["fit_ledger_sha256"])
    p.need(ledger.get("output") == str(root.resolve()) and ledger.get("candidate") == manifest["candidate"]
           and ledger.get("training_protocol_sha256") == protocol_sha and ledger.get("corpus_sha256") == corpus_sha
           and ledger.get("updates_reserved") == 2048 and ledger.get("arm") == protocol.get("arm", p.ARM)
           and all(ledger.get(k) == v for k, v in p.recovery_identity(protocol).items()), "GLOBAL_FIT_LEDGER_BINDING")
    return manifest


def run(protocol_path, protocol_sha, corpus_path, corpus_sha, root, model_directory,
        model_manifest_sha, output, max_seconds=7200):
    p.need(0 < max_seconds <= 7200, "BOUNDED_REPLAY_TIME")
    protocol = p.pinned(protocol_path, protocol_sha)
    p.validate_protocol(protocol, root)
    corpus = p.pinned(corpus_path, corpus_sha)
    model = validate_model(model_directory, model_manifest_sha, protocol_sha, corpus_sha, protocol)
    candidate = model["candidate"]
    ledger = Path(protocol["global_ledger"])
    fits = [p.read_json(path) for path in ledger.glob("fit-*.json")
            if p.read_json(path).get("arm") in (p.ARM, p.RECOVERY_ARM)]
    p.need(len(fits) == 2 and {f["candidate"] for f in fits} == set(p.CANDIDATES), "BOTH_INDEPENDENT_FITS_BEFORE_HOLDOUT")
    for fit in fits:
        other = Path(fit["output"])
        validate_model(other, p.file_sha(other / "MODEL_MANIFEST.json"), protocol_sha, corpus_sha, protocol)
    output = Path(output)
    output.mkdir(exist_ok=False, mode=0o700)
    claim = ledger / ("holdout-" + candidate + ".json")
    p.write_once(claim, {"schema": "kws-weak-holdout-once-v2" if p.is_recovery(protocol) else "kws-weak-holdout-once-v1",
                        "arm": protocol["arm"], **p.recovery_identity(protocol), "candidate": candidate,
                        "model_manifest_sha256": model_manifest_sha, "protocol_sha256": protocol_sha,
                        "corpus_sha256": corpus_sha, "output": str(output.resolve()), "retry_allowed": False})
    counts = {"native_forwards_attempted": 0, "native_forwards_completed": 0}
    p.write_once(output / "STARTED.json", {"claim_sha256": p.file_sha(claim), "scope": "weak_intent_holdout_readout",
                                          "promotion_allowed": False})
    began = time.monotonic()
    try:
        import numpy as np
        rows, pcms = p.validate_corpus(corpus, protocol, protocol_sha, root, "holdout")
        runner = output / "native-runner"
        build = compile_runner(runner)
        p.write_once(output / "NATIVE_BUILD.json", build)
        (output / "replays").mkdir()
        observations = []
        noise = protocol["procedural_nonspeech"]
        jobs = [(row["row_id"], pcms[row["row_id"]], row) for row in rows]
        jobs += [("procedural-%02d" % i, p.procedural_pcm(noise["holdout_seed_base"] + i, np), None)
                 for i in range(noise["holdout_count"])]
        for ident, pcm, row in jobs:
            p.need(time.monotonic() - began < max_seconds, "BOUNDED_REPLAY_TIME_EXHAUSTED_NO_RETRY")
            pcm_path = output / "replays" / (ident + ".pcm")
            pcm_path.write_bytes(pcm)
            counts["native_forwards_attempted"] += 1
            paths = run_native(runner, Path(model_directory) / "candidate.kwv7", pcm_path, candidate,
                               protocol["working_point"], output / "replays" / ident,
                               min(120, max(.001, max_seconds - (time.monotonic() - began))))
            _, readback = read_native(*paths[:3], len(pcm) // 2, candidate, protocol["working_point"], np)
            counts["native_forwards_completed"] += 1
            program_seed = None if row else noise["holdout_seed_base"] + int(ident.rsplit("-", 1)[1])
            fixed_silence = program_seed is not None and program_seed % 3 == 2
            observations.append({"row_id": ident, "condition_id": row["condition_id"] if row else "PROCEDURAL_NON_SPEECH",
                "source_id": row["source_id"] if row else "fixed-silence-control" if fixed_silence else "program-seed:" + str(program_seed),
                "engine_family": row["engine_family"] if row else "program",
                "evidence_status": "UNKNOWN" if row else "PROCEDURAL_NON_SPEECH",
                "program_seed": program_seed, "repeated_fixed_control": fixed_silence,
                "pcm_sha256": p.digest(pcm), "pcm_samples": len(pcm) // 2,
                "native_receipt_sha256": p.file_sha(output / "replays" / ident / "RETURNED.json"), **readback})
        grouped = defaultdict(lambda: {"planned": 0, "returned": 0, "triggered": 0, "events": 0, "maximum_complete_scores": []})
        for row in observations:
            key = row["condition_id"]
            group = grouped[key]
            group["planned"] += 1; group["returned"] += 1
            group["triggered"] += int(bool(row["event_samples"]))
            group["events"] += len(row["event_samples"])
            group["maximum_complete_scores"].append(row["maximum_complete_score"])
        report = {"schema": "kws-weak-intent-holdout-readout-v2" if p.is_recovery(protocol) else "kws-weak-intent-holdout-readout-v1",
                  "arm": protocol["arm"], **p.recovery_identity(protocol), "status": "ACTUAL_NATIVE_DIAGNOSTIC_READOUT_NOT_QUALIFIED",
                  "candidate": candidate, "model_manifest_sha256": model_manifest_sha,
                  "protocol_sha256": protocol_sha, "corpus_sha256": corpus_sha,
                  "working_point": protocol["working_point"], "threshold_selected": False,
                  "independent_heldout_sources": 4, "planned_speech_rows": 48,
                  "all_speech_evidence_status": "UNKNOWN", "counts_by_generation_intent": dict(grouped),
                  "rows": observations, "counts": counts, "native_build": build,
                  "word_end_latency_available": False, "speech_false_reject_rate_available": False,
                  "procedural_control_scope": "8 fresh seeded noise draws and 4 repetitions of the same fixed silence control",
                  "whole_track_speech_false_alarm_rate_available": False,
                  "source_qualification_id": None, "synthetic_research_qualified": False,
                  "promotion_allowed": False, "elapsed_seconds": time.monotonic() - began}
        p.write_once(output / "READOUT.json", report)
        return report
    except BaseException as exc:
        p.write_once(output / "FAILED.json", {"status": "FAILED_NO_RETRY", "error_type": type(exc).__name__,
                                              "error": str(exc), "counts": counts})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "corpus", "model-manifest"):
        parser.add_argument("--" + name + "-sha256", required=True)
    for name in ("protocol", "corpus", "root", "model-directory", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--max-seconds", default=7200, type=int)
    a = parser.parse_args()
    result = run(a.protocol, a.protocol_sha256, a.corpus, a.corpus_sha256, a.root, a.model_directory,
                 a.model_manifest_sha256, a.output, a.max_seconds)
    print(json.dumps({"status": result["status"], "counts": result["counts"], "promotion_allowed": False}))


if __name__ == "__main__":
    main()
