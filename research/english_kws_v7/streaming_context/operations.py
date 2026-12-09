"""Explicit-count W7/W8 operations; imports perform no numeric/model work."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

from research.english_kws_v7.weak_phone import decoder, model as acoustic
from research.english_kws_v7.weak_phone.train import read_train_pcm, time_left, write_new
from . import protocol as p

FORWARD_CAPS = {"prefixed_noisy_native_request": 2048, "procedural_non_speech": 2048, "export_parity": 192}


def expected_complete_counts(contrast):
    p.need(contrast in p.ARMS, "FIXED_CONTEXT_CONTRAST")
    return {"model_initializations_started": 1, "model_initializations_returned": 1,
            "optimizer_updates_started": 2048, "optimizer_updates_returned": 2048,
            "native_forwards_started": 192, "native_forwards_returned": 192,
            "content_ctc_calls_started": 2048, "content_ctc_calls_returned": 2048,
            "prefix_blank_math_started": 2048, "prefix_blank_math_returned": 2048,
            "prefix_blank_objective_updates": 2048 if contrast == "W8" else 0,
            "speech_blank_loss_calls": 0, "teacher_calls": 0, "old_holdout_model_calls": 0,
            "forwards_started": dict(FORWARD_CAPS), "forwards_returned": dict(FORWARD_CAPS)}


class Counts:
    """Separate192-export contract; never changes the closed W2 96-call guard."""
    def __init__(self, path):
        self.stream = Path(path).open("xb")
        os.chmod(path, 0o600)
        self.values = {key: ({r: 0 for r in value} if isinstance(value, dict) else 0)
                       for key, value in expected_complete_counts("W7").items()}

    def record(self, event, **details):
        self.stream.write(p.canonical({"event": event, "unix_ns": time.time_ns(), **details}))
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def initialize(self, torch):
        p.need(self.values["model_initializations_started"] == 0, "ONE_CONTEXT_MODEL_INITIALIZATION")
        self.values["model_initializations_started"] += 1
        self.record("model_initialization_started")
        result = acoustic.build_model(torch)
        self.values["model_initializations_returned"] += 1
        self.record("model_initialization_returned")
        return result

    def forward(self, role, network, values, row_id=None, view=None):
        p.need(role in FORWARD_CAPS and self.values["forwards_started"][role] < FORWARD_CAPS[role], "FROZEN_CONTEXT_FORWARD_CAP")
        self.values["forwards_started"][role] += 1
        self.record("forward_started", role=role, row_id=row_id, view=view, ordinal=self.values["forwards_started"][role])
        result = network(values)
        self.values["forwards_returned"][role] += 1
        self.record("forward_returned", role=role, row_id=row_id, view=view, ordinal=self.values["forwards_returned"][role])
        return result

    def losses(self, full_speech, original_frames, target_ids, torch):
        p.need(self.values["content_ctc_calls_started"] < 2048 and self.values["prefix_blank_math_started"] < 2048,
               "FIXED2048_CONTENT_AND_PREFIX_LOSS_EVALUATIONS")
        p.need(full_speech.ndim == 3 and full_speech.shape[0] == 1 and full_speech.shape[2] == 26
               and type(original_frames) is int and full_speech.shape[1] == original_frames + 100,
               "FULL_PREFIXED_CAUSAL_SEQUENCE_GEOMETRY")
        self.values["content_ctc_calls_started"] += 1
        self.record("content_ctc_started")
        request = acoustic.request_ctc_loss(full_speech[:, 100:, :], target_ids, torch)
        self.values["content_ctc_calls_returned"] += 1
        self.record("content_ctc_returned")
        self.values["prefix_blank_math_started"] += 1
        self.record("known_zero_prefix_blank_math_started", start_frame=0, stop_exclusive=98)
        prefix = known_prefix_blank_loss(full_speech, original_frames, "programmatic_exact_zero_pcm_prefix", torch)
        self.values["prefix_blank_math_returned"] += 1
        self.record("known_zero_prefix_blank_math_returned")
        return request, prefix

    def close(self):
        self.stream.close()


def prefixed_pcm(original):
    p.need(isinstance(original, bytes) and len(original) % 2 == 0 and 832 <= len(original) // 2 <= 240000,
           "FULL_ORIGINAL_PCM_FOR_EXACT_PREFIX")
    result = bytes(32000) + original
    p.need(result[:32000] == bytes(32000) and result[32000:] == original, "EXACT_ZERO_PREFIX_WHOLE_CONTENT")
    return result


def view_pcm(view, original):
    p.need(view in p.VIEWS, "EXACT_PREDECLARED_EVALUATION_VIEW")
    return original if view == p.VIEWS[0] else prefixed_pcm(original)


def known_prefix_blank_loss(full_logits, original_frames, provenance, torch):
    p.need(provenance == "programmatic_exact_zero_pcm_prefix"
           and full_logits.ndim == 3 and full_logits.shape[0] == 1 and full_logits.shape[2] == 26
           and full_logits.shape[1] == original_frames + 100, "KNOWN_ZERO_PREFIX_PROVENANCE_AND_GEOMETRY")
    # Frame97 has a crossing FFT buffer but zero effective Hann support.
    # Frames98/99 contain original audio and are never blank-supervised here.
    loss = -torch.nn.functional.log_softmax(full_logits[:, :98, :], dim=-1)[..., 0].mean()
    p.need(bool(torch.isfinite(loss)), "FINITE_KNOWN_ZERO_PREFIX_STATISTIC")
    return loss


def objective(request_loss, noise_loss, prefix_loss, contrast):
    weight = p.prefix_blank_weight(contrast)
    base = 0.5 * (request_loss + 0.35 * noise_loss)
    contribution = 0.5 * weight * prefix_loss
    # W7 still evaluates prefix_loss from the same forward, with zero weight.
    return base + contribution, base, contribution


def bytes_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def array_digest(arrays, np):
    """Stable name/shape/dtype/raw f32 hash; no model/RNG/forward operation."""
    digest = hashlib.sha256(b"kws-streaming-context-named-f32-arrays-v1\n")
    items = []
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        p.need(array.dtype == np.float32 and np.isfinite(array).all(), "FINITE_INITIAL_OR_NORMALIZATION_F32")
        raw = array.astype("<f4", copy=False).tobytes(order="C")
        item = {"name": name, "shape": list(array.shape), "dtype": "little-endian-float32", "bytes": len(raw), "sha256": bytes_sha(raw)}
        header = p.canonical({k: item[k] for k in ("name", "shape", "dtype", "bytes")})
        digest.update(header); digest.update(raw)
        items.append(item)
    return {"identity": "named-sorted-f32-arrays-shape-header-and-raw-sha256-v1", "sha256": digest.hexdigest(), "arrays": items}


def record_initialization(output, protocol_sha, contrast, candidate, seed, network, bank, mean, scale, np):
    state = {name: value.detach().cpu().numpy() for name, value in network.state_dict().items()}
    result = {"schema": "kws-streaming-context-initialization-v1", "arm": p.ARMS[contrast], "contrast": contrast,
              "candidate": candidate, "seed": seed, "training_protocol_sha256": protocol_sha,
              "model_initialization_ordinal": 1, "optimizer_updates_before_capture": 0,
              "initial_state": array_digest(state, np),
              "normalization": array_digest({"mel_filters": bank, "train_mean": mean, "train_scale": scale}, np),
              "normalization_scope": "all_original_unpadded_TRAIN96_frames_only",
              "additional_model_initializations_or_forwards": 0}
    write_new(output / "INITIALIZATION.json", result)
    return result


def native_first_return(command, folder, counts, deadline, row_id, view):
    p.need(counts.values["native_forwards_started"] < 192, "FROZEN192_NATIVE_EXPORT_ALLOWANCE")
    counts.values["native_forwards_started"] += 1
    counts.record("native_forward_started", row_id=row_id, view=view, ordinal=counts.values["native_forwards_started"])
    write_new(folder / "PROCESS_STARTED.json", {"argv": command, "attempt": 1, "automatic_retry": False})
    process, began, counted = None, time.monotonic(), False
    names = ("logits.f32", "native.json", "stdout.txt", "stderr.txt")
    try:
        with (folder / "stdout.txt").open("xb") as stdout, (folder / "stderr.txt").open("xb") as stderr:
            # Inherit the worker process group so the parent can kill all work.
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
            try:
                code = process.wait(timeout=min(120.0, time_left(deadline)))
                status = "RETURNED"
            except subprocess.TimeoutExpired:
                process.kill(); code = process.wait(timeout=5); status = "TIMED_OUT"
            counts.values["native_forwards_returned"] += 1
            counted = True
            counts.record("native_forward_returned", row_id=row_id, view=view, ordinal=counts.values["native_forwards_returned"])
            stdout.flush(); stderr.flush(); os.fsync(stdout.fileno()); os.fsync(stderr.fileno())
        record = {"status": status, "returncode": code, "elapsed_seconds": time.monotonic() - began,
                  "outputs": [p.pin(folder / n) for n in names if (folder / n).is_file()]}
        write_new(folder / "PROCESS_RETURNED.json", record)
        p.need(code == 0 and status == "RETURNED", "NATIVE_EXPORT_FIRST_RETURN_FAILED_NO_RETRY")
        return record
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.kill(); process.wait(timeout=5)
        if process is not None and process.poll() is not None and not counted:
            counts.values["native_forwards_returned"] += 1
            counts.record("native_forward_returned_after_exception", row_id=row_id, view=view)
        if not (folder / "PROCESS_RETURNED.json").exists():
            write_new(folder / "PROCESS_RETURNED.json", {"status": "FAILED_FIRST_CALL", "error_type": type(exc).__name__,
                      "message": str(exc), "returncode": process.poll() if process is not None else None,
                      "outputs": [p.pin(folder / n) for n in names if (folder / n).is_file()]})
        raise


def verify_native_report(report, actual, candidate_id, units, protocol_sha, vocabulary_sha, samples, frames, np):
    fixed = {"schema": "kws-weak-phone-native-replay-v1", "decoder": decoder.IDENTITY,
             "candidate_id": candidate_id, "vocabulary_sha256": vocabulary_sha,
             "protocol_sha256": protocol_sha, "classes": 26, "frames": frames,
             "pcm_samples": samples, "logits_dtype": "little-endian-float32"}
    p.need(all(report.get(key) == value for key, value in fixed.items()), "EXACT_FULL_NATIVE_REPORT_IDENTITY")
    greedy = decoder.GreedyPhoneDecoder(candidate_id, units)
    events, collapsed, previous = [], [], None
    for frame, logits in enumerate(actual):
        value = greedy.accept(logits, frame, 512 + 160 * frame)
        if value["argmax"] != previous and value["argmax"] != 0:
            collapsed.append(value["argmax"])
        previous = value["argmax"]
        if value["event"] is not None:
            events.append(value["event"])
    p.need(report["argmax_sequence"] == collapsed and report["cooldown_suppressed_count"] == greedy.suppressed
           and report["event_count"] == len(events) and len(report["events"]) == len(events), "FULL_STREAM_CTC_AND_EVENT_COUNTS")
    for native, expected in zip(report["events"], events):
        p.need(set(native) == set(expected), "NATIVE_EVENT_FIELDS")
        for key in expected:
            if key == "run_peak_margins":
                p.need(len(native[key]) == len(expected[key]) and np.allclose(native[key], expected[key], atol=0.0002, rtol=0.0002),
                       "SAVED_NATIVE_RUN_PEAK_MARGINS")
            else:
                p.need(type(native[key]) is int and native[key] == expected[key], "EXACT_EVENT_CLOCK_AND_SPAN")
    return events


def native_parity(protocol, protocol_sha, contrast, candidate, network, bank, mean, scale, rows, pcms,
                  pack_path, output, counts, torch, np, deadline, units):
    root = output / "TRAIN96-TWO-VIEW-EXPORT-PARITY"
    root.mkdir(exist_ok=False)
    records, largest, stopped = [], 0.0, False
    network.eval()
    with torch.no_grad():
        for view in p.VIEWS:
            view_root = root / view
            view_root.mkdir()
            for row in rows:
                folder = view_root / row["row_id"]
                folder.mkdir(exist_ok=False)
                original = pcms[row["row_id"]]
                prefix_samples = 0 if view == p.VIEWS[0] else 16000
                samples = len(original) // 2 + prefix_samples
                original_frames = 1 + (len(original) // 2 - 512) // 160
                frames = original_frames + (0 if prefix_samples == 0 else 100)
                identity = {"view": view, "row_id": row["row_id"], "source_id": row["source_id"],
                            "original_pcm_sha256": row["pcm_sha256"], "original_pcm_samples": row["pcm_samples"],
                            "original_frames": original_frames, "pcm_samples": samples, "frames": frames,
                            "prefix_samples": prefix_samples, "speech_evidence_status": "UNKNOWN", "qualification_metrics": False}
                if stopped:
                    record = {**identity, "status": "NOT_RUN_AFTER_FIRST_EXPORT_FAILURE", "allclose": False}
                else:
                    try:
                        time_left(deadline)
                        raw = view_pcm(view, original)
                        pcm_path, torch_path = folder / "input.pcm", folder / "torch-first-return.f32"
                        logits_path, report_path = folder / "logits.f32", folder / "native.json"
                        with pcm_path.open("xb") as stream:
                            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
                        features = acoustic.extract_features(raw, bank, torch, np)
                        values = torch.from_numpy(((features - mean) / scale).astype(np.float32)).unsqueeze(0)
                        reference = counts.forward("export_parity", network, values, row["row_id"], view).cpu().numpy()[0]
                        # Keep the first complete neural return before comparison.
                        with torch_path.open("xb") as stream:
                            stream.write(reference.astype("<f4").tobytes()); stream.flush(); os.fsync(stream.fileno())
                        write_new(folder / "TORCH_RETURNED.json", {"input": p.pin(pcm_path), "output": p.pin(torch_path),
                                  "view": view, "row_id": row["row_id"], "shape": list(reference.shape), "attempt": 1})
                        command = [protocol["native_runner"]["path"], str(pack_path), str(pcm_path), str(p.CANDIDATES[candidate]),
                                   protocol["vocabulary"]["sha256"], protocol_sha, str(logits_path), str(report_path)]
                        native_first_return(command, folder, counts, deadline, row["row_id"], view)
                        actual = np.fromfile(logits_path, dtype="<f4")
                        p.need(actual.size == frames * 26, "COMPLETE_TWO_VIEW_NATIVE_LOGITS")
                        actual = actual.reshape(frames, 26)
                        p.need(reference.shape == actual.shape and np.isfinite(reference).all() and np.isfinite(actual).all(),
                               "FINITE_TWO_VIEW_TORCH_C_GEOMETRY")
                        difference = float(np.max(np.abs(reference - actual)))
                        passed = bool(np.allclose(reference, actual, atol=0.0002, rtol=0.0002))
                        report = json.loads(report_path.read_bytes())
                        events = verify_native_report(report, actual, p.CANDIDATES[candidate], units, protocol_sha,
                                                      protocol["vocabulary"]["sha256"], samples, frames, np)
                        record = {**identity, "status": "PASS" if passed else "FAIL_NUMERIC_PARITY", "pcm_sha256": bytes_sha(raw),
                                  "pcm": p.pin(pcm_path), "torch_first_return": p.pin(torch_path),
                                  "native_logits": p.pin(logits_path), "native_report": p.pin(report_path),
                                  "allclose": passed, "max_abs": difference, "events": events,
                                  "decoder_reference_input": "saved_native_C11_logits_not_a_second_model_forward"}
                        largest = max(largest, difference)
                        stopped = not passed
                    except BaseException as exc:
                        record = {**identity, "status": "FAIL_EXPORT_FIRST_ATTEMPT", "allclose": False,
                                  "error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
                                  "preserved_first_outputs": [p.pin(folder / name) for name in
                                      ("input.pcm", "torch-first-return.f32", "logits.f32", "native.json", "stdout.txt", "stderr.txt")
                                      if (folder / name).is_file()]}
                        stopped = True
                write_new(folder / "PARITY.json", record)
                records.append(record)
    p.need(len(records) == 192, "ALL192_EXPORT_SLOTS_REQUIRED")
    result = {"schema": "kws-streaming-context-two-view-export-parity-v1", "arm": p.ARMS[contrast], "contrast": contrast,
              "candidate": candidate, "training_protocol_sha256": protocol_sha, "views": list(p.VIEWS),
              "rows_per_view": 96, "planned_rows": 192, "rows": records, "allclose": all(r["allclose"] for r in records),
              "max_abs": largest, "atol": 0.0002, "rtol": 0.0002,
              "actual_torch_forwards": counts.values["forwards_returned"]["export_parity"],
              "actual_native_forwards": counts.values["native_forwards_returned"],
              "native_dispatch_attempts": counts.values["native_forwards_started"],
              "old_holdout_opened": False, "development_opened": False, "promotion_allowed": False}
    write_new(output / "EXPORT_PARITY.json", result)
    return result
