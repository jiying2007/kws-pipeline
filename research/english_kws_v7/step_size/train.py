"""W5/W6 fixed from-scratch step-size study fits. Import/check do no NN work.

The worker and launcher have new study identities and a new shared-ledger guard.
Frozen W2 pure arithmetic/I/O helpers are reused without modification or patches.
No closed-arm run or protocol admission function is called.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from research.english_kws_v7.weak_phone import format as codec, model as acoustic
from research.english_kws_v7.weak_phone.train import Counts, read_train_pcm, native_parity, time_left, write_new
from . import budget, protocol as p

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def set_learning_rate(optimizer, contrast, step):
    """Apply the fixed recipe to the existing single optimizer; zero RNG/NN."""
    rate = p.learning_rate_for_update(contrast, step)
    p.need(len(optimizer.param_groups) == 1, "ONE_UNCHANGED_ADAMW_PARAMETER_GROUP")
    optimizer.param_groups[0]["lr"] = rate
    return float(optimizer.param_groups[0]["lr"])


def worker(ticket_path):
    ticket = json.loads(Path(ticket_path).read_bytes())
    p.need(ticket["parent_pid"] == os.getppid() and ticket["schema"] == "kws-step-size-worker-ticket-v1", "CLAIMED_PARENT_WORKER_ONLY")
    output = Path(ticket["output"])
    write_new(output / "WORKER_STARTED.json", {"pid": os.getpid(), "ticket": p.pin(ticket_path), "automatic_retries": 0})
    counts = Counts(output / "FORWARD-UPDATE-JOURNAL.jsonl")
    trace = []
    try:
        protocol, dataset, rows, units, sources = p.validate(ticket["protocol"]["path"], ticket["protocol"]["sha256"])
        protocol_sha, candidate, contrast = ticket["protocol"]["sha256"], ticket["candidate"], ticket["contrast"]
        identity = p.read_pin(ticket["reservation"])
        p.need(identity["arm"] == p.ARMS[contrast] and identity["contrast"] == contrast
               and identity["training_protocol_sha256"] == protocol_sha and identity["corpus_sha256"] == protocol["train_dataset"]["sha256"]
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
        optimizer = torch.optim.AdamW(network.parameters(), lr=p.learning_rate_for_update(contrast, 1), weight_decay=0.001)
        source_order = sorted(sources)
        def tensor(pcm):
            feature = acoustic.extract_features(pcm, bank, torch, np)
            return torch.from_numpy(((feature - mean) / scale).astype(np.float32)).unsqueeze(0)
        for step in range(1, 2049):
            time_left(deadline)
            active_learning_rate = set_learning_rate(optimizer, contrast, step)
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
            # Instrumentation only: these losses were already evaluated for the
            # update above. No extra forward, CTC call, update or random draw.
            step_record = {"step": step, "row_id": row["row_id"], "source_id": row["source_id"],
                           "speech_frames": int(speech.shape[1]), "target_units": len(row["target_ids"]),
                           "loss": float(loss.detach()), "request_ctc_per_frame": float(request_loss.detach()),
                           "procedural_noise_blank": float(noise_loss.detach()),
                           "learning_rate": active_learning_rate, "noise_seed": noise_seed}
            trace.append(step_record)
            counts.record("existing_step_loss_recorded", **step_record)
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
        p.need(len(trace) == 2048, "ALL_EXISTING_STEP_LOSSES_RECORDED")
        write_new(output / "TRAINING_TRACE.json", {"schema": "kws-step-size-training-trace-v1",
                  "arm": p.ARMS[contrast], "contrast": contrast, "candidate": candidate,
                  "training_protocol_sha256": protocol_sha, "rows": trace, "counts": counts.values, "selected_step": 2048,
                  "reporting": protocol["reporting"],
                  "speech_evidence_status": "UNKNOWN", "speech_binary_negative_labels": 0,
                  "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True})
        manifest = {"schema": "kws-step-size-model-v1", "arm": p.ARMS[contrast], "contrast": contrast, "candidate": candidate,
                    "candidate_id": p.CANDIDATES[candidate], "seed": identity["seed"], "parameters": codec.PARAMETERS,
                    "pack": p.pin(pack_path), "checkpoint": p.pin(checkpoint), "npz": p.pin(output / "candidate.npz"),
                    "training_protocol_sha256": protocol_sha, "train_dataset": protocol["train_dataset"],
                    "paired_w4_protocol": protocol["paired_w4_protocol"], "study_plan": protocol["study_plan"],
                    "training_trace": p.pin(output / "TRAINING_TRACE.json"),
                    "sole_experimental_change": protocol["contrasts"][contrast]["comparison"],
                    "contrast_pack_binding": protocol["contrast_pack_binding"],
                    "vocabulary": protocol["vocabulary"], "fit_reservation": ticket["reservation"], "selected_step": 2048,
                    "parity": p.pin(output / "EXPORT_PARITY.json"), "decoder": protocol["decoder"],
                    "speech_evidence_status": "UNKNOWN", "human_gold": False, "synthetic_research_qualified": False,
                    "promotion_allowed": False, "old_holdout_opened": False, "counts": counts.values}
        write_new(output / "MODEL_MANIFEST.json", manifest)
        write_new(output / "RETURNED.json", {"status": "STEP_SIZE_MODEL_EXPORTED_NOT_QUALIFIED", "model_manifest": p.pin(output / "MODEL_MANIFEST.json"),
                  "counts": counts.values, "parity_passed": parity["allclose"], "automatic_retries": 0})
        return 0
    except BaseException as exc:
        write_new(output / "FAILED.json", {"status": "FAILED_RESERVED_FIT_NO_RETRY", "error_type": type(exc).__name__,
                  "message": str(exc), "traceback": traceback.format_exc(), "counts": counts.values,
                  "trace": trace, "reservation_consumed": True, "promotion_allowed": False})
        return 1
    finally:
        counts.close()


def run(protocol_path, protocol_sha, contrast, candidate):
    protocol, dataset, rows, units, sources = p.validate(protocol_path, protocol_sha)
    p.need(contrast in p.ARMS and candidate in p.CANDIDATES, "FIXED_NEW_CONTRAST_AND_CANDIDATE")
    output = Path(protocol["output_directories"][contrast][candidate])
    output.mkdir(exist_ok=False, mode=0o700)
    identity, ledger_path, ledger_sha = budget.reserve_fit(protocol, protocol_sha, protocol["train_dataset"]["sha256"], contrast, candidate, output)
    reservation = p.short_pin(ledger_path, ledger_sha)
    started = time.monotonic()
    deadline = started + 7200.0
    write_new(output / "STARTED.json", {"schema": "kws-step-size-parent-started-v1", "reservation": reservation,
              "identity": identity, "max_seconds": 7200, "model_construction_in_parent": False})
    ticket = {"schema": "kws-step-size-worker-ticket-v1", "parent_pid": os.getpid(),
              "protocol": p.short_pin(Path(protocol_path).absolute(), protocol_sha), "contrast": contrast, "candidate": candidate,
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
            proc = subprocess.Popen([protocol["runtime"]["python"]["path"], "-m", "research.english_kws_v7.step_size.train",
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


def expected_complete_counts():
    return {"model_initializations_started": 1, "model_initializations_returned": 1,
            "optimizer_updates_started": 2048, "optimizer_updates_returned": 2048,
            "native_forwards_started": 96, "native_forwards_returned": 96,
            "speech_blank_loss_calls": 0, "teacher_calls": 0, "old_holdout_model_calls": 0,
            "forwards_started": {"noisy_native_request": 2048, "procedural_non_speech": 2048, "export_parity": 96},
            "forwards_returned": {"noisy_native_request": 2048, "procedural_non_speech": 2048, "export_parity": 96}}


def validate_saved_trace(trace, contrast, candidate, protocol_sha, sources):
    """Check all existing records using metadata only; never recompute a loss."""
    p.need(trace["schema"] == "kws-step-size-training-trace-v1" and trace["arm"] == p.ARMS[contrast]
           and trace["contrast"] == contrast and trace["candidate"] == candidate
           and trace["training_protocol_sha256"] == protocol_sha and trace["selected_step"] == 2048
           and trace["speech_evidence_status"] == "UNKNOWN" and trace["speech_binary_negative_labels"] == 0
           and trace["ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed"] is True,
           "EXACT_SAVED_STUDY_TRACE_IDENTITY")
    p.need(trace["reporting"] == p.DEFAULTS["reporting"] and trace["counts"] == expected_complete_counts(),
           "EXACT_COMPLETE_TRACE_REPORTING_AND_CALL_COUNTS")
    records = trace["rows"]
    p.need(len(records) == 2048 and len(sources) == 8 and all(len(group) == 12 for group in sources.values()),
           "FULL_TRACE_AND_TRAIN_MATRIX_REQUIRED")
    source_order = sorted(sources)
    sorted_sources = {key: sorted(value, key=lambda row: row["row_id"]) for key, value in sources.items()}
    noise_base = p.DEFAULTS["training"]["procedural_noise"]["seed_bases"][candidate]
    for step, record in enumerate(records, 1):
        source = source_order[(step - 1) % 8]
        row = sorted_sources[source][((step - 1) // 8) % 12]
        p.need(set(record) == set(p.DEFAULTS["reporting"]["fields"]), "ALL_EXISTING_TRACE_FIELDS")
        p.need(type(record["step"]) is int and record["step"] == step
               and record["row_id"] == row["row_id"] and record["source_id"] == source
               and type(record["speech_frames"]) is int
               and record["speech_frames"] == 1 + (row["pcm_samples"] - 512) // 160
               and type(record["target_units"]) is int and record["target_units"] == len(row["target_ids"])
               and type(record["noise_seed"]) is int and record["noise_seed"] == noise_base + step,
               "EXACT_SAVED_ROW_SOURCE_GEOMETRY_AND_NOISE_SEED")
        p.need(type(record["learning_rate"]) is float
               and record["learning_rate"] == p.learning_rate_for_update(contrast, step), "EXACT_ACTUAL_STEP_LEARNING_RATE")
        for key in ("loss", "request_ctc_per_frame", "procedural_noise_blank"):
            p.need(type(record[key]) in (int, float) and math.isfinite(record[key]), "FINITE_EXISTING_TRACE_SCALARS")
        p.need(math.isclose(record["loss"], 0.5 * (record["request_ctc_per_frame"] + 0.35 * record["procedural_noise_blank"]),
                            rel_tol=1e-5, abs_tol=1e-6), "ORIGINAL_FLOAT32_LOSS_FORMULA")
    return records


def compare_prefix_traces(w5, w6, candidate, protocol_sha, sources):
    """Exactly compare the prespecified prefix without NN/CTC/gradient/RNG work."""
    left = validate_saved_trace(w5, "W5", candidate, protocol_sha, sources)
    right = validate_saved_trace(w6, "W6", candidate, protocol_sha, sources)
    fields = p.DEFAULTS["reporting"]["fields"]
    differences = [{"step": step + 1, "differing_fields": [key for key in fields if a[key] != b[key]]}
                   for step, (a, b) in enumerate(zip(left[:1536], right[:1536])) if a != b]
    next_fields = [key for key in fields if key != "learning_rate"]
    next_differences = [key for key in next_fields if left[1536][key] != right[1536][key]]
    passed = not differences and not next_differences
    return {"candidate": candidate, "status": "PAIRED_PREFIX_PASS" if passed else "PAIRED_PREFIX_MISMATCH",
            "paired_prefix_passed": passed, "all_steps_verified_per_trace": 2048,
            "first_1536_records_exact": not differences, "prefix_differences": differences,
            "step_1537_preupdate_loss_and_identity_equal_except_lr": not next_differences,
            "step_1537_differing_fields_except_lr": next_differences,
            "step_1537_actual_learning_rates": {"W5": left[1536]["learning_rate"], "W6": right[1536]["learning_rate"]},
            "earliest_possible_preupdate_loss_difference_step": 1538,
            "failure_policy": "A mismatch invalidates the intended paired implementation; no fit retry or model selection.",
            "new_model_forward_ctc_gradient_update_or_rng_calls": 0}


def prefix_check(protocol_path, protocol_sha, output_path):
    """Read final manifest/trace/claim JSON only; do not open packs or audio."""
    protocol, dataset, rows, units, sources = p.validate(protocol_path, protocol_sha)
    output_path = Path(output_path).absolute()
    p.need(not output_path.exists() and output_path.suffix == ".json", "NEW_PREFIX_CHECK_ARTIFACT_ONLY")
    results = {}
    for candidate in ("MERO", "VOSEN"):
        custody, traces = {}, {}
        try:
            for contrast in ("W5", "W6"):
                directory = Path(protocol["output_directories"][contrast][candidate])
                returned_pin = p.pin(directory / "RETURNED.json")
                returned = p.read_pin(returned_pin)
                p.need(returned["status"] == "STEP_SIZE_MODEL_EXPORTED_NOT_QUALIFIED" and returned["parity_passed"] is True,
                       "FINAL_MODEL_RETURN_REQUIRED_FOR_PAIRING")
                manifest_pin = returned["model_manifest"]
                p.need(Path(manifest_pin["path"]) == directory / "MODEL_MANIFEST.json", "EXACT_CONTRAST_MODEL_MANIFEST_PATH")
                manifest = p.read_pin(manifest_pin)
                p.need(manifest["schema"] == "kws-step-size-model-v1" and manifest["arm"] == p.ARMS[contrast]
                       and manifest["contrast"] == contrast and manifest["candidate"] == candidate
                       and manifest["candidate_id"] == p.CANDIDATES[candidate]
                       and manifest["training_protocol_sha256"] == protocol_sha and manifest["selected_step"] == 2048
                       and manifest["seed"] == protocol["training"]["seeds"][candidate]
                       and manifest["counts"] == expected_complete_counts()
                       and manifest["contrast_pack_binding"] == protocol["contrast_pack_binding"],
                       "FINAL_MANIFEST_CONTRAST_AND_PROTOCOL_BINDING")
                p.need(Path(manifest["training_trace"]["path"]) == directory / "TRAINING_TRACE.json"
                       and Path(manifest["pack"]["path"]) == directory / "candidate.kwph"
                       and manifest["pack"]["bytes"] == codec.PACK_BYTES, "MANIFEST_BINDS_TRACE_AND_WHOLE_PACK_PIN")
                reservation = p.read_pin(manifest["fit_reservation"])
                p.need(reservation["arm"] == p.ARMS[contrast] and reservation["contrast"] == contrast
                       and reservation["candidate"] == candidate and reservation["training_protocol_sha256"] == protocol_sha
                       and reservation["output"] == str(directory), "MATCHING_CONTRAST_FIT_CLAIM")
                traces[contrast] = p.read_pin(manifest["training_trace"])
                custody[contrast] = {"returned": returned_pin, "model_manifest": manifest_pin,
                                     "training_trace": manifest["training_trace"], "fit_reservation": manifest["fit_reservation"],
                                     "pack_pin_from_manifest_not_opened": manifest["pack"]}
            results[candidate] = {**compare_prefix_traces(traces["W5"], traces["W6"], candidate, protocol_sha, sources), "custody": custody}
        except Exception as exc:
            results[candidate] = {"candidate": candidate, "status": "PAIRING_UNAVAILABLE_OR_INVALID", "paired_prefix_passed": False,
                                  "error_type": type(exc).__name__, "message": str(exc), "custody": custody,
                                  "fit_retry_allowed": False, "candidate_kept_in_planned_denominator": True}
    all_pass = all(value["paired_prefix_passed"] for value in results.values())
    report = {"schema": "kws-step-size-paired-prefix-check-v1", "protocol": p.short_pin(Path(protocol_path).absolute(), protocol_sha),
              "study_plan": protocol["study_plan"], "planned_candidates": 2, "planned_traces": 4, "candidates": results,
              "status": "ALL_PAIRED_PREFIXES_PASS" if all_pass else "PAIRED_IMPLEMENTATION_NOT_ESTABLISHED",
              "all_pass": all_pass, "new_model_initializations": 0, "new_neural_forwards": 0, "new_ctc": 0,
              "new_gradients": 0, "new_updates": 0, "new_rng_draws": 0, "new_native_acoustic_calls": 0,
              "waveform_payload_reads": 0, "weight_payload_reads": 0, "old_holdout_payload_reads": 0,
              "qualification": False, "model_selection": False}
    write_new(output_path, report)
    print(json.dumps({"status": report["status"], "result": p.pin(output_path), "new_nn": 0}))
    return 0 if all_pass else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    launch = sub.add_parser("run")
    prefix = sub.add_parser("prefix-check")
    for child in (check, launch, prefix):
        child.add_argument("--protocol", required=True)
        child.add_argument("--protocol-sha256", required=True)
    prefix.add_argument("--output-json", required=True)
    launch.add_argument("--contrast", choices=("W5", "W6"), required=True)
    launch.add_argument("--candidate", choices=("MERO", "VOSEN"), required=True)
    child = sub.add_parser("_worker")
    child.add_argument("--ticket", required=True)
    args = parser.parse_args()
    if args.command == "_worker":
        return worker(args.ticket)
    if args.command == "prefix-check":
        return prefix_check(args.protocol, args.protocol_sha256, args.output_json)
    if args.command == "check":
        protocol, dataset, rows, units, sources = p.validate(args.protocol, args.protocol_sha256)
        print(json.dumps({"status": "METADATA_ONLY_READY", "train_rows": len(rows), "source_roots": len(sources),
                          "classes": len(units), "model_initializations": 0, "model_forwards": 0,
                          "fits_reserved": 0, "waveform_payloads_opened": 0}))
        return 0
    return run(args.protocol, args.protocol_sha256, args.contrast, args.candidate)


if __name__ == "__main__":
    raise SystemExit(main())
