"""Explicitly reserved new weak-request phone fits; import/check do no NN work.

Only the run subcommand reserves a fit and launches its one-shot worker. This
module never relabels UNKNOWN speech or reads an old HOLDOUT waveform.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import wave

from . import budget, decoder, format as codec, model as acoustic, protocol as p

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def write_new(path, value):
    with Path(path).open("xb") as stream:
        os.chmod(path, 0o600)
        stream.write(p.canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


class Counts:
    def __init__(self, path):
        self.stream = Path(path).open("xb")
        os.chmod(path, 0o600)
        self.values = {"model_initializations_started": 0, "model_initializations_returned": 0,
                       "optimizer_updates_started": 0, "optimizer_updates_returned": 0,
                       "native_forwards_started": 0, "native_forwards_returned": 0,
                       "speech_blank_loss_calls": 0, "teacher_calls": 0, "old_holdout_model_calls": 0,
                       "forwards_started": {"noisy_native_request": 0, "procedural_non_speech": 0, "export_parity": 0},
                       "forwards_returned": {"noisy_native_request": 0, "procedural_non_speech": 0, "export_parity": 0}}

    def record(self, event, **details):
        self.stream.write(p.canonical({"event": event, "unix_ns": time.time_ns(), **details}))
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def initialize(self, torch):
        p.need(self.values["model_initializations_started"] == 0, "EXACTLY_ONE_NEW_MODEL_INITIALIZATION")
        self.values["model_initializations_started"] += 1
        self.record("model_initialization_started")
        result = acoustic.build_model(torch)
        self.values["model_initializations_returned"] += 1
        self.record("model_initialization_returned")
        return result

    def forward(self, role, network, values, row_id=None):
        p.need(role in self.values["forwards_started"], "EXPLICIT_NEW_FORWARD_ROLE")
        p.need(self.values["forwards_started"][role] < {"noisy_native_request": 2048, "procedural_non_speech": 2048, "export_parity": 96}[role],
               "FROZEN_FORWARD_ALLOWANCE_EXHAUSTED")
        self.values["forwards_started"][role] += 1
        self.record("forward_started", role=role, ordinal=self.values["forwards_started"][role], row_id=row_id)
        result = network(values)
        self.values["forwards_returned"][role] += 1
        self.record("forward_returned", role=role, ordinal=self.values["forwards_returned"][role], row_id=row_id)
        return result

    def close(self):
        self.stream.close()


def read_train_pcm(protocol, row):
    p.need(row["role"] == "train" and row["evidence_status"] == {"MERO": "UNKNOWN", "VOSEN": "UNKNOWN"}, "ONLY_ORIGINAL_UNKNOWN_TRAIN_PCM")
    root = Path(protocol["train_root"])
    path = root / row["wav"]["path"]
    p.need(path.resolve().is_relative_to(root.resolve()), "ORIGINAL_TRAIN_ROOT_BOUNDARY")
    raw = path.read_bytes()
    p.need(hashlib.sha256(raw).hexdigest() == row["wav"]["sha256"], "ORIGINAL_TRAIN_WAV_SHA")
    with wave.open(io.BytesIO(raw), "rb") as stream:
        p.need((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype()) == (1, 2, 16000, "NONE"), "ORIGINAL_FULL_TRAIN_PCM_FORMAT")
        count = stream.getnframes()
        p.need(count == row["pcm_samples"] and 832 <= count <= 256000, "ORIGINAL_TRAIN_PCM_COUNT")
        pcm = stream.readframes(count)
        p.need(len(pcm) == count * 2 and not stream.readframes(1), "FULL_ORIGINAL_TRAIN_PCM")
    p.need(hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"], "ORIGINAL_TRAIN_PCM_SHA")
    return pcm


def time_left(deadline):
    value = deadline - time.monotonic()
    p.need(value > 0, "FIT_DEADLINE_EXHAUSTED_NO_RETRY")
    return value


def native_parity(protocol, protocol_sha, candidate, network, bank, mean, scale, rows, pcms,
                  pack_path, output, counts, torch, np, deadline, units):
    directory = output / "TRAIN96-EXPORT-PARITY"
    directory.mkdir(exist_ok=False)
    records, largest = [], 0.0
    network.eval()
    with torch.no_grad():
        for row in rows:
            time_left(deadline)
            raw = pcms[row["row_id"]]
            features = acoustic.extract_features(raw, bank, torch, np)
            values = torch.from_numpy(((features - mean) / scale).astype(np.float32)).unsqueeze(0)
            reference = counts.forward("export_parity", network, values, row["row_id"]).cpu().numpy()[0]
            folder = directory / row["row_id"]
            folder.mkdir(exist_ok=False)
            pcm_path, logits_path, report_path = folder / "input.pcm", folder / "logits.f32", folder / "native.json"
            torch_path = folder / "torch-first-return.f32"
            with torch_path.open("xb") as stream:
                stream.write(reference.astype("<f4", copy=False).tobytes(order="C"))
            with pcm_path.open("xb") as stream:
                stream.write(raw)
            command = [protocol["native_runner"]["path"], str(pack_path), str(pcm_path), str(p.CANDIDATES[candidate]),
                       protocol["vocabulary"]["sha256"], protocol_sha, str(logits_path), str(report_path)]
            write_new(folder / "STARTED.json", {"command": command, "row_id": row["row_id"], "pcm_sha256": row["pcm_sha256"], "automatic_retries": 0})
            p.need(counts.values["native_forwards_started"] < 96, "FROZEN_NATIVE_PARITY_ALLOWANCE_EXHAUSTED")
            counts.values["native_forwards_started"] += 1
            counts.record("native_forward_started", row_id=row["row_id"], ordinal=counts.values["native_forwards_started"])
            completed = subprocess.run(command, check=True, capture_output=True, timeout=min(120.0, time_left(deadline)))
            write_new(folder / "PROCESS_RETURNED.json", {"returncode": completed.returncode,
                      "stdout": completed.stdout.decode("utf-8", errors="replace"), "stderr": completed.stderr.decode("utf-8", errors="replace")})
            counts.values["native_forwards_returned"] += 1
            counts.record("native_forward_returned", row_id=row["row_id"], ordinal=counts.values["native_forwards_returned"])
            expected_frames = 1 + (len(raw) // 2 - 512) // 160
            actual = np.fromfile(logits_path, dtype="<f4")
            p.need(actual.size == expected_frames * 26, "COMPLETE_NATIVE_26_PHONE_LOGITS")
            actual = actual.reshape(expected_frames, 26)
            p.need(reference.shape == actual.shape and np.isfinite(reference).all() and np.isfinite(actual).all(), "FINITE_REAL_TORCH_C11_PARITY_GEOMETRY")
            difference = float(np.max(np.abs(reference - actual)))
            passed = bool(np.allclose(reference, actual, atol=0.0002, rtol=0.0002))
            report = json.loads(report_path.read_bytes())
            p.need(report["frames"] == expected_frames and report["pcm_samples"] == len(raw) // 2, "NATIVE_NO_PADDING_OR_CROPPING")
            greedy = decoder.GreedyPhoneDecoder(p.CANDIDATES[candidate], units)
            events, collapsed, previous = [], [], None
            for frame, logits in enumerate(actual):
                value = greedy.accept(logits, frame, 512 + 160 * frame)
                if value["argmax"] != previous and value["argmax"] != 0:
                    collapsed.append(value["argmax"])
                previous = value["argmax"]
                if value["event"] is not None:
                    events.append(value["event"])
            p.need(report["argmax_sequence"] == collapsed and report["cooldown_suppressed_count"] == greedy.suppressed,
                   "FROZEN_GREEDY_PHONE_C11_SEMANTICS")
            p.need([e["available_after_sample"] for e in report["events"]] == [e["available_after_sample"] for e in events],
                   "EXACT_NEW_DECODER_CALLBACK_CLOCKS")
            record = {"row_id": row["row_id"], "pcm_sha256": row["pcm_sha256"], "frames": expected_frames,
                      "allclose": passed, "max_abs": difference, "native_logits": p.pin(logits_path),
                      "torch_first_return": p.pin(torch_path), "native_report": p.pin(report_path), "events": events,
                      "decoder_reference_input": "the_saved_native_C11_logits_not_a_second_model_forward",
                      "speech_evidence_status": "UNKNOWN", "qualification_metrics": False}
            write_new(folder / "PARITY.json", record)
            records.append(record)
            largest = max(largest, difference)
            p.need(passed, "REAL_FINAL_CHECKPOINT_C11_PARITY_FAILED_NO_RETRY")
    p.need(len(records) == 96, "ALL_TRAIN96_EXPORT_PARITY_REQUIRED")
    result = {"schema": "kws-weak-phone-export-parity-v1", "allclose": True, "rows": records,
              "max_abs": largest, "atol": 0.0002, "rtol": 0.0002, "actual_torch_forwards": 96, "actual_native_forwards": 96,
              "old_holdout_opened": False, "development_opened": False, "promotion_allowed": False}
    write_new(output / "EXPORT_PARITY.json", result)
    return result


def worker(ticket_path):
    ticket = json.loads(Path(ticket_path).read_bytes())
    p.need(ticket["parent_pid"] == os.getppid() and ticket["schema"] == "kws-weak-phone-worker-ticket-v1", "CLAIMED_PARENT_WORKER_ONLY")
    output = Path(ticket["output"])
    write_new(output / "WORKER_STARTED.json", {"pid": os.getpid(), "ticket": p.pin(ticket_path), "automatic_retries": 0})
    counts = Counts(output / "FORWARD-UPDATE-JOURNAL.jsonl")
    trace = []
    try:
        protocol, dataset, rows, units, sources = p.validate(ticket["protocol"]["path"], ticket["protocol"]["sha256"])
        protocol_sha, candidate = ticket["protocol"]["sha256"], ticket["candidate"]
        identity = p.read_pin(ticket["reservation"])
        p.need(identity["training_protocol_sha256"] == protocol_sha and identity["corpus_sha256"] == protocol["train_dataset"]["sha256"]
               and identity["candidate"] == candidate and identity["seed"] == protocol["training"]["seeds"][candidate]
               and identity["output"] == str(output), "FROZEN_ONE_FIT_RESERVATION")
        p.need(p.sha(sys.executable) == protocol["runtime"]["python"]["sha256"], "PINNED_TRAINING_INTERPRETER")
        actual_versions = {name: importlib.metadata.version(name) for name in protocol["runtime"]["packages"]}
        p.need(actual_versions == protocol["runtime"]["packages"], "EXACT_TRAINING_RUNTIME_VERSIONS")
        deadline = ticket["deadline_monotonic"]
        time_left(deadline)
        import numpy as np
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = False
        torch.manual_seed(identity["seed"])
        rng = np.random.default_rng(identity["seed"])
        pcms = {row["row_id"]: read_train_pcm(protocol, row) for row in rows}
        bank = acoustic.make_mel_bank(np)
        features = [acoustic.extract_features(pcms[row["row_id"]], bank, torch, np) for row in rows]
        all_frames = np.concatenate(features)
        mean = all_frames.mean(axis=0).astype(np.float32)
        scale = np.maximum(all_frames.std(axis=0), 1e-5).astype(np.float32)
        del features, all_frames
        time_left(deadline)
        network = counts.initialize(torch)
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.00012, weight_decay=0.001)
        source_order = sorted(sources)
        def tensor(pcm):
            feature = acoustic.extract_features(pcm, bank, torch, np)
            return torch.from_numpy(((feature - mean) / scale).astype(np.float32)).unsqueeze(0)
        for step in range(1, 2049):
            time_left(deadline)
            source = source_order[(step - 1) % 8]
            row = sources[source][((step - 1) // 8) % 12]
            network.train()
            optimizer.zero_grad(set_to_none=True)
            speech = counts.forward("noisy_native_request", network, tensor(acoustic.augment_pcm(pcms[row["row_id"]], rng, np)), row["row_id"])
            noise_seed = protocol["training"]["procedural_noise"]["seed_bases"][candidate] + step
            noise = counts.forward("procedural_non_speech", network, tensor(acoustic.procedural_pcm(noise_seed, np)))
            request_loss = acoustic.request_ctc_loss(speech, row["target_ids"], torch)
            noise_loss = acoustic.procedural_blank_loss(noise, "independent_programmatic_non_speech", torch)
            loss = 0.5 * (request_loss + 0.35 * noise_loss)
            p.need(bool(torch.isfinite(loss)), "FINITE_NEW_WEAK_PHONE_LOSS")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0, error_if_nonfinite=True)
            p.need(counts.values["optimizer_updates_started"] < 2048, "FROZEN_UPDATE_ALLOWANCE_EXHAUSTED")
            counts.values["optimizer_updates_started"] += 1
            counts.record("optimizer_update_started", step=step, row_id=row["row_id"])
            optimizer.step()
            counts.values["optimizer_updates_returned"] += 1
            counts.record("optimizer_update_returned", step=step, row_id=row["row_id"])
            if step % 64 == 0:
                trace.append({"step": step, "loss": float(loss.detach()), "request_ctc_per_frame": float(request_loss.detach()),
                              "procedural_noise_blank": float(noise_loss.detach())})
        p.need(counts.values["optimizer_updates_returned"] == 2048, "FINAL_2048_CHECKPOINT_ONLY")
        time_left(deadline)
        checkpoint = output / "final-2048.pt"
        with checkpoint.open("xb") as stream:
            torch.save(network.state_dict(), stream)
        # Reload the actual final saved bytes into the sole existing model.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        network.load_state_dict(saved, strict=True)
        network.eval()
        state = {name: value.detach().cpu().numpy().copy() for name, value in network.state_dict().items()}
        pack = codec.pack_arrays(state, bank, mean, scale, p.CANDIDATES[candidate], protocol["vocabulary"]["sha256"], protocol_sha, np)
        pack_path = output / "candidate.kwph"
        with pack_path.open("xb") as stream:
            stream.write(pack)
        np.savez(output / "candidate.npz", **state, mel_filters=bank, train_mean=mean, train_scale=scale)
        write_new(output / "CHECKPOINT_RELOADED.json", {"checkpoint": p.pin(checkpoint), "same_model_instance": True,
                  "strict_state_dict": True, "weights_only": True, "selected_step": 2048, "pack": p.pin(pack_path)})
        parity = native_parity(protocol, protocol_sha, candidate, network, bank, mean, scale, rows, pcms,
                               pack_path, output, counts, torch, np, deadline, units)
        p.need(counts.values["forwards_returned"] == {"noisy_native_request": 2048, "procedural_non_speech": 2048, "export_parity": 96}
               and counts.values["native_forwards_returned"] == 96, "EXACT_FROZEN_FORWARD_COUNTS")
        write_new(output / "TRAINING_TRACE.json", {"rows": trace, "counts": counts.values, "selected_step": 2048,
                  "speech_evidence_status": "UNKNOWN", "speech_binary_negative_labels": 0,
                  "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True})
        manifest = {"schema": "kws-weak-phone-model-v1", "arm": budget.ARM, "candidate": candidate,
                    "candidate_id": p.CANDIDATES[candidate], "seed": identity["seed"], "parameters": codec.PARAMETERS,
                    "pack": p.pin(pack_path), "checkpoint": p.pin(checkpoint), "npz": p.pin(output / "candidate.npz"),
                    "training_protocol_sha256": protocol_sha, "train_dataset": protocol["train_dataset"],
                    "vocabulary": protocol["vocabulary"], "fit_reservation": ticket["reservation"], "selected_step": 2048,
                    "parity": p.pin(output / "EXPORT_PARITY.json"), "decoder": protocol["decoder"],
                    "speech_evidence_status": "UNKNOWN", "human_gold": False, "synthetic_research_qualified": False,
                    "promotion_allowed": False, "old_holdout_opened": False, "counts": counts.values}
        write_new(output / "MODEL_MANIFEST.json", manifest)
        write_new(output / "RETURNED.json", {"status": "WEAK_PHONE_MODEL_EXPORTED_NOT_QUALIFIED", "model_manifest": p.pin(output / "MODEL_MANIFEST.json"),
                  "counts": counts.values, "parity_passed": parity["allclose"], "automatic_retries": 0})
        return 0
    except BaseException as exc:
        write_new(output / "FAILED.json", {"status": "FAILED_RESERVED_FIT_NO_RETRY", "error_type": type(exc).__name__,
                  "message": str(exc), "traceback": traceback.format_exc(), "counts": counts.values,
                  "trace": trace, "reservation_consumed": True, "promotion_allowed": False})
        return 1
    finally:
        counts.close()


def run(protocol_path, protocol_sha, candidate):
    protocol, dataset, rows, units, sources = p.validate(protocol_path, protocol_sha)
    p.need(candidate in p.CANDIDATES, "FIXED_NEW_CANDIDATE")
    output = Path(protocol["output_directories"][candidate])
    output.mkdir(exist_ok=False, mode=0o700)
    identity, ledger_path, ledger_sha = budget.reserve_fit(protocol, protocol_sha, protocol["train_dataset"]["sha256"], candidate, output)
    reservation = p.short_pin(ledger_path, ledger_sha)
    started = time.monotonic()
    deadline = started + 7200.0
    write_new(output / "STARTED.json", {"schema": "kws-weak-phone-parent-started-v1", "reservation": reservation,
              "identity": identity, "max_seconds": 7200, "model_construction_in_parent": False})
    ticket = {"schema": "kws-weak-phone-worker-ticket-v1", "parent_pid": os.getpid(),
              "protocol": p.short_pin(Path(protocol_path).absolute(), protocol_sha), "candidate": candidate,
              "output": str(output), "reservation": reservation, "deadline_monotonic": deadline}
    ticket_path = output / "TICKET.json"
    write_new(ticket_path, ticket)
    cache = output / "python-cache"
    cache.mkdir()
    env = dict(os.environ)
    env.update(PYTHONPATH=os.pathsep.join(protocol["runtime"]["import_paths"] + [str(REPO)]), PYTHONNOUSERSITE="1",
               PYTHONPYCACHEPREFIX=str(cache), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    proc = None
    try:
        with (output / "worker.log").open("xb") as log:
            proc = subprocess.Popen([protocol["runtime"]["python"]["path"], "-m", "research.english_kws_v7.weak_phone.train",
                                     "_worker", "--ticket", str(ticket_path)], cwd=REPO, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = proc.wait(timeout=time_left(deadline))
        status = "RETURNED" if code == 0 and (output / "RETURNED.json").is_file() else "FAILED_NO_RETRY"
        write_new(output / "PARENT_RETURNED.json", {"status": status, "returncode": code,
                  "elapsed_seconds": time.monotonic() - started, "reservation": reservation, "retry_allowed": False})
        return 0 if status == "RETURNED" else 2
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        write_new(output / "PARENT_FAILED.json", {"status": "FAILED_RESERVED_FIT_NO_RETRY", "error_type": type(exc).__name__,
                  "message": str(exc), "reservation": reservation, "elapsed_seconds": time.monotonic() - started,
                  "counts_source": "durable FORWARD-UPDATE-JOURNAL.jsonl; started calls remain consumed even if no returned event",
                  "retry_allowed": False})
        raise
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    launch = sub.add_parser("run")
    for child in (check, launch):
        child.add_argument("--protocol", required=True)
        child.add_argument("--protocol-sha256", required=True)
    launch.add_argument("--candidate", choices=("MERO", "VOSEN"), required=True)
    child = sub.add_parser("_worker")
    child.add_argument("--ticket", required=True)
    args = parser.parse_args()
    if args.command == "_worker":
        return worker(args.ticket)
    if args.command == "check":
        protocol, dataset, rows, units, sources = p.validate(args.protocol, args.protocol_sha256)
        print(json.dumps({"status": "METADATA_ONLY_READY", "train_rows": len(rows), "source_roots": len(sources),
                          "classes": len(units), "model_initializations": 0, "model_forwards": 0,
                          "fits_reserved": 0, "waveform_payloads_opened": 0}))
        return 0
    return run(args.protocol, args.protocol_sha256, args.candidate)


if __name__ == "__main__":
    raise SystemExit(main())
