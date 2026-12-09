"""Bounded independent 43k FSMN training under the NEW source contract.

No old plan is enabled. No CAL/LOCKED PCM is read. A model is exported only
after actual PyTorch/C11 logit parity on admitted TRAIN/DEV, with no product claim.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "training")]
from common import canonical, digest, is_digest, member, need, object_hash, read_json, write_once
from snapshot import ARMS, verify_snapshot
import english_kws_dual_track_v7_train as model_code

IDS = {"VOSEN": ("hey-vosen-v7", 1), "MERO": ("hey-mero-v7", 2)}
CHECKPOINTS = (192, 512, 1024, 2048)
SEEDS = {"MERO": (74001, 74003, 74005), "VOSEN": (74002, 74004, 74006)}
PROTOCOL = {
    "schema": "kws-exploration-training-protocol-v1",
    "scope": "exploration_only", "promotion_allowed": False,
    "architecture": "causal-fsmn-ctc-v1-43876", "max_fits": 16, "max_total_updates": 32768,
    "updates_per_fit": 2048, "checkpoints": list(CHECKPOINTS), "seed_schedule": SEEDS,
    "optimizer": {"name": "AdamW", "learning_rate": .00012, "weight_decay": .001, "max_grad_norm": 5.0},
    "augmentation": {"gain": [.75, 1.0, 1.25], "program_noise_snr_db": [20, 35],
                     "rir_probability": .3, "rir_reflections_ms": [10, 25, 60]},
    "selection": "minimum worst-source balanced DEV loss; earliest checkpoint wins ties",
    "calibration_for_weights": False, "locked_for_weights": False,
    "parity_atol": .0002, "parity_rtol": .0002,
}


def protocol_document():
    files = [Path(__file__), HERE / "common.py", HERE / "snapshot.py", HERE / "source_evidence.py", Path(model_code.__file__)]
    return {**PROTOCOL, "implementation_sha256": {p.name: digest(p.read_bytes()) for p in files}}


def protocol_hash():
    return object_hash(protocol_document())


class ExecutionCounts:
    def __init__(self):
        self.attempted = {key: 0 for key in ("train", "development", "export_parity")}
        self.completed = dict(self.attempted)
        self.updates = 0
        self.native_attempted = 0
        self.native_completed = 0

    def call(self, kind, model, values):
        self.attempted[kind] += 1
        result = model(values)
        self.completed[kind] += 1
        return result

    def report(self):
        return {"actual_optimizer_updates": self.updates, "attempted_forwards": dict(self.attempted),
                "completed_forwards": dict(self.completed), "native_forwards_attempted": self.native_attempted,
                "native_forwards_completed": self.native_completed}


def reserve_fit(ledger, candidate, arm, seed_index, snapshot_sha, release_sha256, selection=None, selection_sha256=None):
    need(candidate in IDS and arm in ARMS and type(seed_index) is int and 0 <= seed_index <= 2, "FIT_IDENTITY")
    need(is_digest(release_sha256) and is_digest(snapshot_sha), "EXTERNAL_ADMISSION_PINS_REQUIRED")
    if seed_index:
        need(isinstance(selection, dict) and selection.get("schema") == "kws-exploration-recipe-selection-v1"
             and selection.get("training_protocol_sha256") == protocol_hash()
             and selection.get("candidate") == candidate and selection.get("baseline") == "L1"
             and selection.get("selected_arm") in ARMS and arm in ("L1", selection["selected_arm"])
             and is_digest(selection_sha256) and digest(canonical(selection) + b"\n") == selection_sha256,
             "REPEATED_SEEDS_ONLY_BASELINE_AND_SELECTED_RECIPE")
    ledger = Path(ledger)
    ledger.mkdir(exist_ok=True, mode=0o700)
    # One study-level atomic lock serializes resource allocation. Never silently
    # remove a stale lock after interruption: the interrupted fit stays consumed.
    lock = ledger / ".allocation-lock"
    lock.mkdir()
    try:
        existing = [p for p in ledger.glob("fit-*.json") if p.is_file()]
        need(len(existing) < PROTOCOL["max_fits"], "TOTAL_FIT_BUDGET_EXHAUSTED")
        identity = {"candidate": candidate, "arm": arm, "seed_index": seed_index,
                    "seed": SEEDS[candidate][seed_index], "snapshot_sha256": snapshot_sha,
                    "release_sha256": release_sha256, "selection_sha256": selection_sha256,
                    "training_protocol_sha256": protocol_hash(), "updates_reserved": 2048}
        for path in existing:
            old = read_json(path)
            need((old["candidate"], old["arm"], old["seed_index"]) != (candidate, arm, seed_index),
                 "FIT_ALREADY_STARTED_NO_RETRY")
            need(old["training_protocol_sha256"] == protocol_hash(), "LEDGER_PROTOCOL_CHANGED")
            if old["candidate"] == candidate and old["arm"] == arm:
                need(old["release_sha256"] == release_sha256 and old["snapshot_sha256"] == snapshot_sha,
                     "REPEATED_SEEDS_MUST_USE_FROZEN_ADMISSION")
            if old["candidate"] == candidate and old["seed_index"] and seed_index:
                need(old["selection_sha256"] == selection_sha256, "RECIPE_SELECTION_CHANGED_BETWEEN_SEEDS")
        need(sum(read_json(p)["updates_reserved"] for p in existing) + 2048 <= 32768,
             "TOTAL_UPDATE_BUDGET_EXHAUSTED")
        ident = object_hash(identity)
        write_once(ledger / ("fit-" + ident + ".json"), identity)
        return identity
    finally:
        lock.rmdir()


def augment_pcm(raw, rng, np):
    """Deterministic TRAIN-only synthetic channel/noise, never new mother rows."""
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768
    if rng.random() < .3:
        impulse = np.zeros(961)
        impulse[0] = 1.0
        for sample, amplitude in ((160, .22), (400, .12), (960, .06)):
            impulse[sample] = amplitude * rng.uniform(.5, 1.0)
        signal = np.convolve(signal, impulse, mode="full")[:len(signal)]
    gain = (.75, 1.0, 1.25)[int(rng.integers(3))]
    signal *= gain
    rms = float(np.sqrt(np.mean(signal * signal)))
    snr = rng.uniform(20.0, 35.0)
    signal += rng.normal(0.0, rms * 10 ** (-snr / 20.0), size=signal.size)
    peak = float(np.max(np.abs(signal)))
    if peak > .98:
        signal *= .98 / peak
    return np.rint(signal * 32768).astype("<i2").tobytes()


def loss_for(logits, positive, torch, functional):
    ctc_loss, blank, margin = model_code.positive_sequence_loss(logits, torch, functional)
    return ctc_loss + functional.softplus(.5 - 4 * margin) if positive else .35 * blank + functional.softplus(.5 + 4 * margin)


def dev_metrics(model, rows, features, mean, scale, counts, torch, np):
    by_source = defaultdict(lambda: {0: [], 1: []})
    model.eval()
    with torch.no_grad():
        for row in rows:
            values = torch.from_numpy(((features[row["row_id"]] - mean) / scale).astype(np.float32)).unsqueeze(0)
            logits = counts.call("development", model, values)
            loss = loss_for(logits, bool(row["label"]), torch, torch.nn.functional)
            need(bool(torch.isfinite(loss)), "FINITE_DEV_LOSS")
            by_source[row["source_id"]][row["label"]].append(float(loss))
    losses = {}
    for source, groups in by_source.items():
        need(groups[0] and groups[1], "DEV_SOURCE_POSITIVE_AND_NEGATIVE")
        losses[source] = .5 * (sum(groups[0]) / len(groups[0]) + sum(groups[1]) / len(groups[1]))
    return {"worst_source_balanced_loss": max(losses.values()), "source_balanced_loss": losses,
            "rows": len(rows), "threshold_selected": False}


def export_parity(model, state, bank, mean, scale, rows, snapshot, output, keyword_id, counts, torch, np, deadline=None):
    pack = model_code.pack_model(state, bank, mean, scale, keyword_id, np)
    pack_path = output / "candidate.kwv7"
    pack_path.write_bytes(pack)
    runner = output / "parity-runner"
    base = HERE.parent
    sources = [base / name for name in ("v7_c11_dump_logits.c", "v7_ctc.c", "v7_kws_stream.c", "v7_device_binding.c")]
    sources.append(ROOT / "tools/sha256.c")
    command = ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-fast-math",
               *map(str, sources), "-lm", "-o", str(runner)]
    subprocess.run(command, check=True, capture_output=True, timeout=120)
    largest = 0.0
    native_forwards = 0
    compared_frames = 0
    allclose = True
    model.eval()
    scratch = output / "parity-input.pcm"
    logits_path = output / "parity-output.f32"
    with torch.no_grad():
        for row in rows:
            need(deadline is None or time.monotonic() < deadline, "FIT_WALL_CLOCK_EXHAUSTED_NO_RETRY")
            pcm = member(snapshot, row["pcm_path"], row["pcm_sha256"], 1024 * 1024)
            features = model_code.extract_features(pcm, bank, torch, np)
            tensor = torch.from_numpy(((features - mean) / scale).astype(np.float32)).unsqueeze(0)
            reference = counts.call("export_parity", model, tensor).cpu().numpy()[0]
            scratch.write_bytes(pcm)
            if logits_path.exists():
                logits_path.unlink()
            native_forwards += 1
            counts.native_attempted += 1
            subprocess.run([str(runner), str(pack_path), str(scratch), str(keyword_id), str(logits_path)],
                           check=True, capture_output=True,
                           timeout=min(120, max(.001, deadline - time.monotonic())) if deadline is not None else 120)
            actual = np.fromfile(logits_path, dtype="<f4").reshape(-1, 4)
            need(actual.shape == reference.shape and np.isfinite(actual).all(), "C11_FRAME_GEOMETRY")
            counts.native_completed += 1
            compared_frames += len(actual)
            largest = max(largest, float(np.max(np.abs(actual - reference))))
            allclose = allclose and bool(np.allclose(actual, reference, atol=PROTOCOL["parity_atol"], rtol=PROTOCOL["parity_rtol"]))
    scratch.unlink(missing_ok=True)
    logits_path.unlink(missing_ok=True)
    result = {"passed": allclose, "allclose": allclose, "max_abs": largest,
              "native_forwards": native_forwards, "compared_frames": compared_frames,
              "atol": PROTOCOL["parity_atol"], "rtol": PROTOCOL["parity_rtol"],
              "runner_sha256": digest(runner.read_bytes()), "source_sha256": {p.name: digest(p.read_bytes()) for p in sources}}
    write_once(output / "EXPORT_PARITY.json", result)
    need(allclose, "ACTUAL_PYTORCH_C11_EXPORT_PARITY_FAILED")
    return pack, result


def run(snapshot, candidate, output, ledger, release_path, release_sha256,
        seed_index=0, selection=None, selection_sha256=None, max_seconds=7200):
    manifest, snapshot_sha = verify_snapshot(snapshot, candidate, release_path=release_path, release_sha256=release_sha256)
    need(max_seconds > 0 and max_seconds <= 7200, "BOUNDED_WALL_CLOCK")
    output = Path(output)
    output.mkdir(exist_ok=False, mode=0o700)
    identity = reserve_fit(ledger, candidate, manifest["arm"], seed_index, snapshot_sha, release_sha256, selection, selection_sha256)
    write_once(output / "STARTED.json", {**identity, "promotion_allowed": False, "max_seconds": max_seconds})
    write_once(output / "TRAINING_PROTOCOL.json", protocol_document())
    counts = ExecutionCounts()
    began = time.monotonic()
    try:
        import numpy as np
        import torch
        import torch.nn.functional as functional
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = False
        torch.manual_seed(identity["seed"])
        rng = np.random.default_rng(identity["seed"])
        rows = manifest["rows"]
        train_rows = [r for r in rows if r["role"] == "train"]
        dev_rows = [r for r in rows if r["role"] == "development"]
        bank = model_code.make_mel_bank(np)
        pcms = {r["row_id"]: member(snapshot, r["pcm_path"], r["pcm_sha256"], 1024 * 1024) for r in rows}
        features = {}
        for key, pcm in pcms.items():
            need(time.monotonic() - began < max_seconds, "FIT_WALL_CLOCK_EXHAUSTED_NO_RETRY")
            features[key] = model_code.extract_features(pcm, bank, torch, np)
        train_matrix = np.concatenate([features[r["row_id"]] for r in train_rows])
        mean = train_matrix.mean(axis=0).astype(np.float32)
        scale = np.maximum(train_matrix.std(axis=0), 1e-5).astype(np.float32)
        del train_matrix
        groups = sorted({r["source_id"] for r in train_rows})
        positives, negatives = {}, {}
        for group in groups:
            positives[group] = sorted([r for r in train_rows if r["source_id"] == group and r["label"]], key=lambda r: r["row_id"])
            negatives[group] = defaultdict(list)
            for row in train_rows:
                if row["source_id"] == group and not row["label"]:
                    negatives[group][row["condition_id"]].append(row)
            need(positives[group] and len(negatives[group]) == 11, "BALANCED_SOURCE_CONDITIONS")
        model = model_code.build_model(torch)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00012, weight_decay=.001)
        dev_history, trace = [], []
        best_metric, best_state, best_step = float("inf"), None, None
        for step in range(1, 2049):
            need(time.monotonic() - began < max_seconds, "FIT_WALL_CLOCK_EXHAUSTED_NO_RETRY")
            group = groups[(step - 1) % len(groups)]
            position = (step - 1) // len(groups)
            pos = positives[group][position % len(positives[group])]
            conditions = sorted(negatives[group])
            neg_rows = negatives[group][conditions[position % len(conditions)]]
            neg = neg_rows[(position // len(conditions)) % len(neg_rows)]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for row in (pos, neg):
                enhanced = augment_pcm(pcms[row["row_id"]], rng, np)
                values = model_code.extract_features(enhanced, bank, torch, np)
                tensor = torch.from_numpy(((values - mean) / scale).astype(np.float32)).unsqueeze(0)
                logits = counts.call("train", model, tensor)
                losses.append(loss_for(logits, bool(row["label"]), torch, functional))
            loss = (losses[0] + losses[1]) / 2
            need(bool(torch.isfinite(loss)), "FINITE_TRAINING_LOSS")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            counts.updates += 1
            if step % 64 == 0 or step in CHECKPOINTS:
                trace.append({"step": step, "loss": float(loss.detach())})
            if step in CHECKPOINTS:
                metric = dev_metrics(model, dev_rows, features, mean, scale, counts, torch, np)
                dev_history.append({"step": step, **metric})
                torch.save(model.state_dict(), output / ("checkpoint-%04d.pt" % step))
                if metric["worst_source_balanced_loss"] < best_metric:
                    best_metric, best_step = metric["worst_source_balanced_loss"], step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state, strict=True)
        model.eval()
        checkpoint = output / "candidate.pt"
        torch.save(best_state, checkpoint)
        # Reload independently before exporting; the final pack is the selected DEV checkpoint.
        reloaded = model_code.build_model(torch)
        reloaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        reloaded.eval()
        np.savez(output / "candidate.npz", mel_filters=bank, train_mean=mean, train_scale=scale,
                 **{k: v.numpy() for k, v in best_state.items()})
        pack, parity = export_parity(reloaded, best_state, bank, mean, scale, rows, snapshot, output,
                                     IDS[candidate][1], counts, torch, np, began + max_seconds)
        model_manifest = {"schema": "kws-exploration-trained-model-v1", "candidate": candidate,
            "candidate_id": IDS[candidate][0], "keyword_id": IDS[candidate][1], "pack_bytes": len(pack),
            "pack_sha256": digest(pack), "checkpoint_sha256": digest(checkpoint.read_bytes()),
            "candidate_manifest_sha256": digest((Path(snapshot) / "MANIFEST.json").read_bytes()),
            "snapshot_sha256": snapshot_sha, "source_qualification_id": manifest["source_qualification_id"],
            "training_release_sha256": release_sha256,
            "training_protocol_sha256": protocol_hash(), "export_parity_passed": parity["passed"],
            "export_parity": parity,
            "export_parity_sha256": digest((output / "EXPORT_PARITY.json").read_bytes()),
            "synthetic_research_only": True, "promotion_allowed": False,
            "selected_checkpoint_step": best_step, "seed": identity["seed"], "arm": manifest["arm"],
            "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}}
        write_once(output / "MODEL_MANIFEST.json", model_manifest)
        report = {"status": "EXPLORATION_FIT_COMPLETE_NOT_QUALIFIED", "candidate": candidate,
                  "arm": manifest["arm"], "seed_index": seed_index, "seed": identity["seed"],
                  "training_protocol_sha256": protocol_hash(), "snapshot_sha256": snapshot_sha,
                  "counts": counts.report(), "development": dev_history, "training_trace": trace,
                  "selected_step": best_step, "selected_dev_metric": best_metric,
                  "model_manifest_sha256": digest((output / "MODEL_MANIFEST.json").read_bytes()),
                  "calibration_pcm_opened": False, "locked_test_pcm_opened": False, "promotion_allowed": False}
        write_once(output / "RETURNED.json", report)
        return report
    except BaseException as exc:
        write_once(output / "FAILED.json", {"status": "FAILED_NO_RETRY", "error_type": type(exc).__name__,
                    "error": str(exc), "counts": counts.report(), "promotion_allowed": False})
        raise


def select_recipe(paths, candidate, output):
    records = [read_json(path) for path in paths]
    need(len(records) == 4 and {r.get("arm") for r in records} == set(ARMS)
         and all(r.get("candidate") == candidate and r.get("seed_index") == 0
                 and r.get("status") == "EXPLORATION_FIT_COMPLETE_NOT_QUALIFIED"
                 and r.get("training_protocol_sha256") == protocol_hash() for r in records),
         "ALL_FOUR_PREREGISTERED_INITIAL_ARMS_REQUIRED")
    selected = min(records, key=lambda r: (r["selected_dev_metric"], r["arm"]))
    value = {"schema": "kws-exploration-recipe-selection-v1", "candidate": candidate, "baseline": "L1",
             "selected_arm": selected["arm"], "training_protocol_sha256": protocol_hash(),
             "reports_sha256": [digest(Path(p).read_bytes()) for p in paths], "promotion_allowed": False}
    write_once(output, value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--candidate", choices=tuple(IDS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--release-sha256")
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--select-reports", type=Path, nargs=4)
    parser.add_argument("--max-seconds", type=int, default=7200)
    args = parser.parse_args()
    if args.protocol:
        print(json.dumps({"protocol": protocol_document(), "sha256": protocol_hash()}, ensure_ascii=False, indent=2))
        return
    if args.select_reports:
        need(args.candidate and args.output, "SELECTION_CANDIDATE_OUTPUT_REQUIRED")
        select_recipe(args.select_reports, args.candidate, args.output)
        print("selection_sha256=" + digest(args.output.read_bytes()))
        return
    need(all((args.snapshot, args.candidate, args.output, args.ledger, args.release, args.release_sha256)),
         "SNAPSHOT_CANDIDATE_OUTPUT_LEDGER_EXTERNAL_RELEASE_REQUIRED")
    report = run(args.snapshot, args.candidate, args.output, args.ledger, args.release, args.release_sha256,
                 args.seed_index, read_json(args.selection) if args.selection else None,
                 args.selection_sha256, args.max_seconds)
    print(json.dumps({"status": report["status"], "counts": report["counts"], "promotion_allowed": False}))


if __name__ == "__main__":
    main()
