"""W7/W8 fixed from-scratch streaming-context study fits. Import/check do no NN work.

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
from .operations import (Counts, read_train_pcm, native_parity, time_left, write_new, prefixed_pcm,
                         bytes_sha, record_initialization, objective, expected_complete_counts)
from . import budget, protocol as p

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def set_learning_rate(optimizer, contrast, step):
    """Apply the original fixed W4 rate to one optimizer; zero RNG/NN."""
    p.need(contrast in p.ARMS and type(step) is int and 1 <= step <= 2048, "FIXED_CONTEXT_UPDATE")
    rate = p.DEFAULTS["training"]["optimizer"]["learning_rate"]
    p.need(len(optimizer.param_groups) == 1, "ONE_UNCHANGED_ADAMW_PARAMETER_GROUP")
    optimizer.param_groups[0]["lr"] = rate
    return float(optimizer.param_groups[0]["lr"])


def worker(ticket_path):
    ticket = json.loads(Path(ticket_path).read_bytes())
    p.need(ticket["parent_pid"] == os.getppid() and ticket["schema"] == "kws-streaming-context-worker-ticket-v1", "CLAIMED_PARENT_WORKER_ONLY")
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
        initialization = record_initialization(output, protocol_sha, contrast, candidate,
                                               identity["seed"], network, bank, mean, scale, np)
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.0012, weight_decay=0.001)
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
            augmented = acoustic.augment_pcm(pcms[row["row_id"]], rng, np)
            full_pcm = prefixed_pcm(augmented)
            original_frames = 1 + (len(augmented) // 2 - 512) // 160
            speech = counts.forward("prefixed_noisy_native_request", network, tensor(full_pcm), row["row_id"])
            noise_seed = protocol["training"]["procedural_noise"]["seed_bases"][candidate] + step
            noise_pcm = acoustic.procedural_pcm(noise_seed, np)
            noise = counts.forward("procedural_non_speech", network, tensor(noise_pcm))
            request_loss, prefix_loss = counts.losses(speech, original_frames, row["target_ids"], torch)
            noise_loss = acoustic.procedural_blank_loss(noise, "independent_programmatic_non_speech", torch)
            loss, base_loss, prefix_contribution = objective(request_loss, noise_loss, prefix_loss, contrast)
            p.need(bool(torch.isfinite(loss)), "FINITE_NEW_WEAK_PHONE_LOSS")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0, error_if_nonfinite=True)
            p.need(counts.values["optimizer_updates_started"] < 2048, "FROZEN_UPDATE_ALLOWANCE_EXHAUSTED")
            counts.values["optimizer_updates_started"] += 1
            counts.record("optimizer_update_started", step=step, row_id=row["row_id"])
            optimizer.step()
            counts.values["optimizer_updates_returned"] += 1
            if contrast == "W8":
                counts.values["prefix_blank_objective_updates"] += 1
            counts.record("optimizer_update_returned", step=step, row_id=row["row_id"])
            # Instrumentation only: these losses were already evaluated for the
            # update above. No extra forward, CTC call, update or random draw.
            step_record = {"step": step, "row_id": row["row_id"], "source_id": row["source_id"],
                           "original_speech_frames": original_frames, "total_speech_frames": int(speech.shape[1]),
                           "target_units": len(row["target_ids"]), "loss": float(loss.detach()),
                           "base_loss": float(base_loss.detach()), "request_ctc_per_original_frame": float(request_loss.detach()),
                           "procedural_noise_blank": float(noise_loss.detach()), "known_prefix_blank": float(prefix_loss.detach()),
                           "weighted_prefix_contribution": float(prefix_contribution.detach()),
                           "learning_rate": active_learning_rate, "noise_seed": noise_seed,
                           "augmented_original_pcm_sha256": bytes_sha(augmented), "prefixed_pcm_sha256": bytes_sha(full_pcm),
                           "procedural_noise_pcm_sha256": bytes_sha(noise_pcm)}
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
        parity = native_parity(protocol, protocol_sha, contrast, candidate, network, bank, mean, scale, rows, pcms,
                               pack_path, output, counts, torch, np, deadline, units)
        p.need(len(trace) == 2048, "ALL_EXISTING_STEP_LOSSES_RECORDED")
        write_new(output / "TRAINING_TRACE.json", {"schema": "kws-streaming-context-training-trace-v1",
                  "arm": p.ARMS[contrast], "contrast": contrast, "candidate": candidate,
                  "training_protocol_sha256": protocol_sha, "rows": trace, "counts": counts.values, "selected_step": 2048,
                  "reporting": protocol["reporting"], "initialization": p.pin(output / "INITIALIZATION.json"),
                  "speech_evidence_status": "UNKNOWN", "speech_binary_negative_labels": 0,
                  "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True})
        p.need(parity["allclose"] is True and counts.values == expected_complete_counts(contrast),
               "ALL192_TWO_VIEW_PARITY_AND_EXACT_CONTEXT_CALL_COUNTS")
        manifest = {"schema": "kws-streaming-context-model-v1", "arm": p.ARMS[contrast], "contrast": contrast, "candidate": candidate,
                    "candidate_id": p.CANDIDATES[candidate], "seed": identity["seed"], "parameters": codec.PARAMETERS,
                    "pack": p.pin(pack_path), "checkpoint": p.pin(checkpoint), "npz": p.pin(output / "candidate.npz"),
                    "training_protocol_sha256": protocol_sha, "train_dataset": protocol["train_dataset"],
                     "paired_w4_protocol": protocol["paired_w4_protocol"], "study_plan": protocol["study_plan"],
                     "conditional_design": protocol["conditional_design"], "boundary_diagnostic": protocol["boundary_diagnostic"],
                     "initialization": p.pin(output / "INITIALIZATION.json"), "evaluation_views": list(p.VIEWS),
                    "training_trace": p.pin(output / "TRAINING_TRACE.json"),
                     "context": protocol["context"], "paired_control": protocol["paired_control"],
                     "prefix_blank_weight_inside_outer_half": p.prefix_blank_weight(contrast),
                    "contrast_pack_binding": protocol["contrast_pack_binding"],
                    "vocabulary": protocol["vocabulary"], "fit_reservation": ticket["reservation"], "selected_step": 2048,
                    "parity": p.pin(output / "EXPORT_PARITY.json"), "decoder": protocol["decoder"],
                    "speech_evidence_status": "UNKNOWN", "human_gold": False, "synthetic_research_qualified": False,
                    "promotion_allowed": False, "old_holdout_opened": False, "counts": counts.values}
        write_new(output / "MODEL_MANIFEST.json", manifest)
        write_new(output / "RETURNED.json", {"status": "STREAMING_CONTEXT_MODEL_EXPORTED_NOT_QUALIFIED", "model_manifest": p.pin(output / "MODEL_MANIFEST.json"),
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
    write_new(output / "STARTED.json", {"schema": "kws-streaming-context-parent-started-v1", "reservation": reservation,
              "identity": identity, "max_seconds": 7200, "model_construction_in_parent": False})
    ticket = {"schema": "kws-streaming-context-worker-ticket-v1", "parent_pid": os.getpid(),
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
            proc = subprocess.Popen([protocol["runtime"]["python"]["path"], "-m", "research.english_kws_v7.streaming_context.train",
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


def validate_saved_trace(trace, contrast, candidate, protocol_sha, sources):
    """Read all saved scalar/input identities without recomputing a loss."""
    p.need(trace["schema"] == "kws-streaming-context-training-trace-v1" and trace["arm"] == p.ARMS[contrast]
           and trace["contrast"] == contrast and trace["candidate"] == candidate
           and trace["training_protocol_sha256"] == protocol_sha and trace["selected_step"] == 2048
           and trace["speech_evidence_status"] == "UNKNOWN" and trace["speech_binary_negative_labels"] == 0
           and trace["ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed"] is True,
           "EXACT_CONTEXT_TRACE_IDENTITY")
    p.need(trace["reporting"] == p.DEFAULTS["reporting"] and trace["counts"] == expected_complete_counts(contrast),
           "EXACT_FULL_CONTEXT_TRACE_COUNTS")
    records = trace["rows"]
    p.need(len(records) == 2048 and len(sources) == 8 and all(len(v) == 12 for v in sources.values()), "COMPLETE_CONTEXT_TRACE_AND_DATA")
    source_order = sorted(sources)
    source_rows = {key: sorted(group, key=lambda r: r["row_id"]) for key, group in sources.items()}
    seed_base = p.DEFAULTS["training"]["procedural_noise"]["seed_bases"][candidate]
    for step, value in enumerate(records, 1):
        source = source_order[(step - 1) % 8]
        row = source_rows[source][((step - 1) // 8) % 12]
        frames = 1 + (row["pcm_samples"] - 512) // 160
        p.need(set(value) == set(p.DEFAULTS["reporting"]["fields"]), "ALL_CONTEXT_TRACE_FIELDS")
        p.need(type(value["step"]) is int and value["step"] == step and value["row_id"] == row["row_id"]
               and value["source_id"] == source and value["original_speech_frames"] == frames
               and value["total_speech_frames"] == frames + 100 and value["target_units"] == len(row["target_ids"])
               and type(value["noise_seed"]) is int and value["noise_seed"] == seed_base + step
               and type(value["learning_rate"]) is float and value["learning_rate"] == 0.0012,
               "EXACT_CONTEXT_STEP_IDENTITY_GEOMETRY_AND_SEEDS")
        for key in ("augmented_original_pcm_sha256", "prefixed_pcm_sha256", "procedural_noise_pcm_sha256"):
            p.need(isinstance(value[key], str) and len(value[key]) == 64
                   and all(c in "0123456789abcdef" for c in value[key]), "ACTUAL_INPUT_SHA256_FORMAT")
        for key in ("loss", "base_loss", "request_ctc_per_original_frame", "procedural_noise_blank", "known_prefix_blank", "weighted_prefix_contribution"):
            p.need(type(value[key]) in (float, int) and math.isfinite(value[key]), "FINITE_EXISTING_CONTEXT_SCALARS")
        base = 0.5 * (value["request_ctc_per_original_frame"] + 0.35 * value["procedural_noise_blank"])
        prefix = 0.5 * p.prefix_blank_weight(contrast) * value["known_prefix_blank"]
        p.need(math.isclose(value["base_loss"], base, rel_tol=1e-5, abs_tol=1e-6)
               and math.isclose(value["weighted_prefix_contribution"], prefix, rel_tol=1e-5, abs_tol=1e-6)
               and math.isclose(value["loss"], value["base_loss"] + value["weighted_prefix_contribution"], rel_tol=1e-5, abs_tol=1e-6),
               "FROZEN_CONTEXT_FLOAT32_LOSS_FORMULA")
    return records


def validate_initialization(value, contrast, candidate, protocol_sha):
    p.need(value["schema"] == "kws-streaming-context-initialization-v1" and value["arm"] == p.ARMS[contrast]
           and value["contrast"] == contrast and value["candidate"] == candidate
           and value["seed"] == p.DEFAULTS["training"]["seeds"][candidate]
           and value["training_protocol_sha256"] == protocol_sha and value["model_initialization_ordinal"] == 1
           and value["optimizer_updates_before_capture"] == 0
           and value["normalization_scope"] == "all_original_unpadded_TRAIN96_frames_only"
           and value["additional_model_initializations_or_forwards"] == 0, "INITIAL_ACTUAL_STATE_RECEIPT")
    for key in ("initial_state", "normalization"):
        digest = value[key]
        p.need(digest["identity"] == "named-sorted-f32-arrays-shape-header-and-raw-sha256-v1"
               and len(digest["sha256"]) == 64 and all(c in "0123456789abcdef" for c in digest["sha256"])
               and digest["arrays"], "INITIAL_ARRAY_DIGEST_IDENTITY")
        p.need([r["name"] for r in digest["arrays"]] == sorted({r["name"] for r in digest["arrays"]}), "SORTED_UNIQUE_ARRAY_DIGESTS")
        expected_shapes = dict(codec.STATE_LAYOUT) if key == "initial_state" else {
            "mel_filters": (257, 40), "train_mean": (40,), "train_scale": (40,)}
        p.need({r["name"]: tuple(r["shape"]) for r in digest["arrays"]} == expected_shapes, "EXACT_CAPTURED_ARRAY_GEOMETRY")
        for item in digest["arrays"]:
            p.need(item["dtype"] == "little-endian-float32" and item["bytes"] == 4 * math.prod(item["shape"])
                   and len(item["sha256"]) == 64 and all(c in "0123456789abcdef" for c in item["sha256"]), "INITIAL_ARRAY_METADATA")


def compare_paired_traces(w7, w8, init7, init8, candidate, protocol_sha, sources):
    left = validate_saved_trace(w7, "W7", candidate, protocol_sha, sources)
    right = validate_saved_trace(w8, "W8", candidate, protocol_sha, sources)
    validate_initialization(init7, "W7", candidate, protocol_sha)
    validate_initialization(init8, "W8", candidate, protocol_sha)
    fields = ["step", "row_id", "source_id", "original_speech_frames", "total_speech_frames", "target_units",
              "learning_rate", "noise_seed", "augmented_original_pcm_sha256", "prefixed_pcm_sha256", "procedural_noise_pcm_sha256"]
    differences = [{"step": i + 1, "differing_fields": [key for key in fields if a[key] != b[key]]}
                   for i, (a, b) in enumerate(zip(left, right)) if any(a[key] != b[key] for key in fields)]
    first_fields = ["base_loss", "request_ctc_per_original_frame", "procedural_noise_blank", "known_prefix_blank"]
    first_differences = [key for key in first_fields if left[0][key] != right[0][key]]
    initial_equal, normalization_equal = init7["initial_state"] == init8["initial_state"], init7["normalization"] == init8["normalization"]
    passed = initial_equal and normalization_equal and not differences and not first_differences
    return {"candidate": candidate, "status": "PAIRED_IMPLEMENTATION_PASS" if passed else "PAIRED_IMPLEMENTATION_MISMATCH",
            "paired_implementation_passed": passed, "records_verified_per_trace": 2048,
            "actual_initial_state_exact": initial_equal, "original_unpadded_normalization_exact": normalization_equal,
            "all2048_actual_input_and_identity_records_exact": not differences, "input_identity_differences": differences,
            "first_step_shared_loss_components_exact": not first_differences, "first_step_component_differences": first_differences,
            "later_loss_equality_required": False, "failure_policy": "Pairing invalidates; no retry, model selection or reserve refund.",
            "new_model_forward_ctc_gradient_update_or_rng_calls": 0}


def pairing_check(protocol_path, protocol_sha, output_path):
    protocol, dataset, rows, units, sources = p.validate(protocol_path, protocol_sha)
    output_path = Path(output_path).absolute()
    p.need(not output_path.exists() and output_path.suffix == ".json", "NEW_CONTEXT_PAIRING_ARTIFACT")
    results = {}
    for candidate in ("MERO", "VOSEN"):
        custody, traces, initials = {}, {}, {}
        try:
            for contrast in ("W7", "W8"):
                directory = Path(protocol["output_directories"][contrast][candidate])
                returned_pin = p.pin(directory / "RETURNED.json")
                returned = p.read_pin(returned_pin)
                p.need(returned["status"] == "STREAMING_CONTEXT_MODEL_EXPORTED_NOT_QUALIFIED" and returned["parity_passed"] is True,
                       "FINAL_TWO_VIEW_MODEL_RETURN")
                manifest_pin = returned["model_manifest"]
                p.need(Path(manifest_pin["path"]) == directory / "MODEL_MANIFEST.json", "EXACT_CONTEXT_MANIFEST_PATH")
                manifest = p.read_pin(manifest_pin)
                p.need(manifest["schema"] == "kws-streaming-context-model-v1" and manifest["arm"] == p.ARMS[contrast]
                       and manifest["contrast"] == contrast and manifest["candidate"] == candidate
                       and manifest["candidate_id"] == p.CANDIDATES[candidate] and manifest["training_protocol_sha256"] == protocol_sha
                       and manifest["selected_step"] == 2048 and manifest["seed"] == protocol["training"]["seeds"][candidate]
                       and manifest["counts"] == expected_complete_counts(contrast)
                       and manifest["evaluation_views"] == list(p.VIEWS)
                       and manifest["contrast_pack_binding"] == protocol["contrast_pack_binding"], "FINAL_CONTEXT_MANIFEST_BINDING")
                p.need(Path(manifest["pack"]["path"]) == directory / "candidate.kwph" and manifest["pack"]["bytes"] == codec.PACK_BYTES
                       and Path(manifest["training_trace"]["path"]) == directory / "TRAINING_TRACE.json"
                       and Path(manifest["initialization"]["path"]) == directory / "INITIALIZATION.json", "CONTEXT_PACK_TRACE_INITIALIZATION_CUSTODY")
                claim = p.read_pin(manifest["fit_reservation"])
                p.need(claim["arm"] == p.ARMS[contrast] and claim["contrast"] == contrast and claim["candidate"] == candidate
                       and claim["training_protocol_sha256"] == protocol_sha and claim["output"] == str(directory), "CONTEXT_FIT_CLAIM")
                traces[contrast] = p.read_pin(manifest["training_trace"])
                p.need(traces[contrast]["initialization"] == manifest["initialization"], "TRACE_BINDS_ACTUAL_INITIALIZATION")
                initials[contrast] = p.read_pin(manifest["initialization"])
                custody[contrast] = {"returned": returned_pin, "model_manifest": manifest_pin,
                                    "training_trace": manifest["training_trace"], "initialization": manifest["initialization"],
                                    "fit_reservation": manifest["fit_reservation"], "pack_pin_from_manifest_not_opened": manifest["pack"]}
            results[candidate] = {**compare_paired_traces(traces["W7"], traces["W8"], initials["W7"], initials["W8"],
                                                        candidate, protocol_sha, sources), "custody": custody}
        except Exception as exc:
            results[candidate] = {"candidate": candidate, "status": "PAIRING_UNAVAILABLE_OR_INVALID", "paired_implementation_passed": False,
                                  "error_type": type(exc).__name__, "message": str(exc), "custody": custody,
                                  "fit_retry_allowed": False, "candidate_retained_in_plan": True}
    all_pass = all(value["paired_implementation_passed"] for value in results.values())
    result = {"schema": "kws-streaming-context-paired-input-initialization-check-v1", "protocol": p.short_pin(Path(protocol_path).absolute(), protocol_sha),
              "study_plan": protocol["study_plan"], "planned_candidates": 2, "planned_traces": 4, "candidates": results,
              "status": "ALL_PAIRED_IMPLEMENTATIONS_PASS" if all_pass else "PAIRED_IMPLEMENTATION_NOT_ESTABLISHED", "all_pass": all_pass,
              "new_model_initializations": 0, "new_neural_forwards": 0, "new_ctc": 0, "new_gradients": 0,
              "new_updates": 0, "new_rng_draws": 0, "new_native_acoustic_calls": 0, "waveform_payload_reads": 0,
              "weight_payload_reads": 0, "old_holdout_payload_reads": 0, "qualification": False, "model_selection": False}
    write_new(output_path, result)
    print(json.dumps({"status": result["status"], "result": p.pin(output_path), "new_nn": 0}))
    return 0 if all_pass else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    launch = sub.add_parser("run")
    paired = sub.add_parser("pairing-check")
    for child in (check, launch, paired):
        child.add_argument("--protocol", required=True)
        child.add_argument("--protocol-sha256", required=True)
    paired.add_argument("--output-json", required=True)
    launch.add_argument("--contrast", choices=("W7", "W8"), required=True)
    launch.add_argument("--candidate", choices=("MERO", "VOSEN"), required=True)
    child = sub.add_parser("_worker")
    child.add_argument("--ticket", required=True)
    args = parser.parse_args()
    if args.command == "_worker":
        return worker(args.ticket)
    if args.command == "pairing-check":
        return pairing_check(args.protocol, args.protocol_sha256, args.output_json)
    if args.command == "check":
        protocol, dataset, rows, units, sources = p.validate(args.protocol, args.protocol_sha256)
        print(json.dumps({"status": "METADATA_ONLY_READY", "train_rows": len(rows), "source_roots": len(sources),
                          "classes": len(units), "views": list(p.VIEWS), "export_rows_per_model": 192,
                          "model_initializations": 0, "model_forwards": 0, "fits_reserved": 0, "waveform_payloads_opened": 0}))
        return 0
    return run(args.protocol, args.protocol_sha256, args.contrast, args.candidate)


if __name__ == "__main__":
    raise SystemExit(main())


