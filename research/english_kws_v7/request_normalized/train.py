"""W3 paired from-scratch request-normalized fits. Import/check do no NN work.

The worker and launcher have new study identities and a new shared-ledger guard.
Frozen W2 pure arithmetic/I/O helpers are reused without modification or patches.
No W2 run or W2 protocol validator is called.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from research.english_kws_v7.weak_phone import format as codec, model as acoustic
from research.english_kws_v7.weak_phone.train import Counts, read_train_pcm, native_parity, time_left, write_new
from . import budget, loss as loss_code, protocol as p

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def worker(ticket_path):
    ticket = json.loads(Path(ticket_path).read_bytes())
    p.need(ticket["parent_pid"] == os.getppid() and ticket["schema"] == "kws-request-normalized-worker-ticket-v1", "CLAIMED_PARENT_WORKER_ONLY")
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
            request_loss = loss_code.request_ctc_loss(speech, row["target_ids"], torch)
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
                           "loss": float(loss.detach()), "request_ctc_per_target_unit": float(request_loss.detach()),
                           "procedural_noise_blank": float(noise_loss.detach())}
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
        write_new(output / "TRAINING_TRACE.json", {"rows": trace, "counts": counts.values, "selected_step": 2048,
                  "reporting": protocol["reporting"],
                  "speech_evidence_status": "UNKNOWN", "speech_binary_negative_labels": 0,
                  "ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed": True})
        manifest = {"schema": "kws-request-normalized-model-v1", "arm": budget.ARM, "candidate": candidate,
                    "candidate_id": p.CANDIDATES[candidate], "seed": identity["seed"], "parameters": codec.PARAMETERS,
                    "pack": p.pin(pack_path), "checkpoint": p.pin(checkpoint), "npz": p.pin(output / "candidate.npz"),
                    "training_protocol_sha256": protocol_sha, "train_dataset": protocol["train_dataset"],
                    "paired_w2_protocol": protocol["paired_w2_protocol"],
                    "sole_experimental_change": "speech_ctc_divisor_frames_T_to_target_units_U",
                    "vocabulary": protocol["vocabulary"], "fit_reservation": ticket["reservation"], "selected_step": 2048,
                    "parity": p.pin(output / "EXPORT_PARITY.json"), "decoder": protocol["decoder"],
                    "speech_evidence_status": "UNKNOWN", "human_gold": False, "synthetic_research_qualified": False,
                    "promotion_allowed": False, "old_holdout_opened": False, "counts": counts.values}
        write_new(output / "MODEL_MANIFEST.json", manifest)
        write_new(output / "RETURNED.json", {"status": "REQUEST_NORMALIZED_MODEL_EXPORTED_NOT_QUALIFIED", "model_manifest": p.pin(output / "MODEL_MANIFEST.json"),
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
    write_new(output / "STARTED.json", {"schema": "kws-request-normalized-parent-started-v1", "reservation": reservation,
              "identity": identity, "max_seconds": 7200, "model_construction_in_parent": False})
    ticket = {"schema": "kws-request-normalized-worker-ticket-v1", "parent_pid": os.getpid(),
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
            proc = subprocess.Popen([protocol["runtime"]["python"]["path"], "-m", "research.english_kws_v7.request_normalized.train",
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
