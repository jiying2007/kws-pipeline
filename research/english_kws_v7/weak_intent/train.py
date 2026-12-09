"""Two bounded real weak-intent fits; UNKNOWN speech is never a blank target."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from research.english_kws_v7.weak_intent import protocol as p
from research.english_kws_v7.weak_intent import replay
import english_kws_dual_track_v7_train as acoustic


class Counts:
    def __init__(self):
        self.attempted = {k: 0 for k in ("weak_positive_intent", "unlabeled_speech", "procedural_non_speech", "export_parity")}
        self.completed = dict(self.attempted)
        self.updates = self.native_attempted = self.native_completed = 0

    def forward(self, role, model, value):
        p.need(role in self.attempted, "EXPLICIT_FORWARD_SUPERVISION_ROLE")
        self.attempted[role] += 1
        output = model(value)
        self.completed[role] += 1
        return output

    def report(self):
        return {"actual_optimizer_updates": self.updates, "attempted_forwards": self.attempted,
                "completed_forwards": self.completed, "native_forwards_attempted": self.native_attempted,
                "native_forwards_completed": self.native_completed,
                "unlabeled_speech_blank_loss_calls": 0, "holdout_model_forwards": 0}


def supervised_loss(logits, role, torch):
    p.need(role in ("weak_positive_intent", "procedural_non_speech"), "UNKNOWN_SPEECH_HAS_NO_SUPERVISED_OR_BLANK_LOSS")
    functional = torch.nn.functional
    ctc, blank, margin = acoustic.positive_sequence_loss(logits, torch, functional)
    return (ctc + functional.softplus(.5 - 4 * margin) if role == "weak_positive_intent"
            else .35 * blank + functional.softplus(.5 + 4 * margin))


def consistency_loss(left, right, torch):
    p.need(left.shape == right.shape and left.ndim == 3 and left.shape[-1] == 4,
           "ALIGNED_UNLABELED_VIEWS_REQUIRED")
    a, b = torch.softmax(left, dim=-1), torch.softmax(right, dim=-1)
    return .5 * ((a - b.detach()).square().mean() + (b - a.detach()).square().mean())


def augment(raw, rng, np):
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    signal *= p.SPEC["augmentation"]["gain"][int(rng.integers(3))]
    rms = float(np.sqrt(np.mean(signal * signal)))
    snr = rng.uniform(*p.SPEC["augmentation"]["noise_snr_db"])
    signal += rng.normal(0.0, rms * 10 ** (-snr / 20), signal.size)
    peak = float(np.max(np.abs(signal)))
    if peak > .98:
        signal *= .98 / peak
    return np.rint(signal * 32768).astype("<i2").tobytes()


def extract_features(pcm, bank, torch, np, protocol):
    """Versioned weak frontend; leave the shared strong/W1 helper unchanged."""
    if not p.is_recovery(protocol):
        return acoustic.extract_features(pcm, bank, torch, np)
    p.need(protocol.get("input_geometry") == p.RECOVERY_SPEC["input_geometry"],
           "FROZEN_W1R_FRONTEND_GEOMETRY")
    p.need(len(pcm) % 2 == 0 and 832 <= len(pcm) // 2 <= 256000, "W1R_THREE_FRAME_INPUT_GEOMETRY")
    waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    signal = torch.from_numpy(waveform)
    window = torch.hann_window(400, periodic=True)
    spectrum = torch.stft(signal, n_fft=512, hop_length=160, win_length=400,
                          window=window, center=False, return_complex=True)
    power = spectrum.abs().square().transpose(0, 1)
    mel = power @ torch.from_numpy(bank)
    features = torch.log1p(mel).cpu().numpy().astype(np.float32)
    expected_frames = 1 + (len(pcm) // 2 - 512) // 160
    p.need(features.shape == (expected_frames, 40) and expected_frames >= 3
           and np.isfinite(features).all(), "FINITE_W1R_40_MEL_FEATURES")
    return features


def export(model, state, bank, mean, scale, rows, pcms, candidate, output, counts,
           torch, np, deadline, protocol):
    pack = acoustic.pack_model(state, bank, mean, scale, p.CANDIDATES[candidate], np)
    pack_path = output / "candidate.kwv7"
    with pack_path.open("xb") as stream:
        stream.write(pack)
    runner = output / "native-runner"
    build = replay.compile_runner(runner)
    p.write_once(output / "NATIVE_BUILD.json", build)
    parity_root = output / "native-train-parity"
    parity_root.mkdir()
    largest, compared = 0.0, 0
    records = []
    model.eval()
    with torch.no_grad():
        for row in rows:
            p.need(time.monotonic() < deadline, "FIT_TIME_EXHAUSTED_NO_RETRY")
            raw = pcms[row["row_id"]]
            features = extract_features(raw, bank, torch, np, protocol)
            tensor = torch.from_numpy(((features - mean) / scale).astype(np.float32)).unsqueeze(0)
            reference = counts.forward("export_parity", model, tensor).cpu().numpy()[0]
            pcm_path = parity_root / (row["row_id"] + ".pcm")
            with pcm_path.open("xb") as stream:
                stream.write(raw)
            counts.native_attempted += 1
            files = replay.run_native(runner, pack_path, pcm_path, candidate, p.POINT,
                                      parity_root / row["row_id"], min(120, max(.001, deadline - time.monotonic())))
            actual, report = replay.read_native(*files[:3], len(raw) // 2, candidate, p.POINT, np, check_decoder=False)
            p.need(reference.shape == actual.shape and np.isfinite(reference).all(), "REAL_TORCH_C11_FRAME_PARITY")
            error = float(np.max(np.abs(reference - actual)))
            passed = bool(np.allclose(reference, actual, atol=.0002, rtol=.0002))
            counts.native_completed += 1
            largest = max(largest, error)
            compared += len(actual)
            records.append({"row_id": row["row_id"], "pcm_sha256": p.digest(raw), "frames": len(actual),
                            "allclose": passed, "max_abs": error,
                            "native_return_sha256": p.file_sha(parity_root / row["row_id"] / "RETURNED.json"),
                            "actual_native_events": len(report["event_samples"])})
            p.need(passed, "ACTUAL_TORCH_C11_EXPORT_PARITY_FAILED")
    result = {"schema": "kws-weak-intent-export-parity-v2" if p.is_recovery(protocol) else "kws-weak-intent-export-parity-v1",
              "arm": protocol["arm"], **p.recovery_identity(protocol), "passed": True, "allclose": True,
              "native_forwards_attempted": counts.native_attempted,
              "native_forwards_completed": counts.native_completed, "compared_frames": compared,
              "max_abs": largest, "atol": .0002, "rtol": .0002, "rows": records,
              "native_build": build, "holdout_pcm_opened": False}
    p.write_once(output / "EXPORT_PARITY.json", result)
    return pack, result


def run(protocol_path, protocol_sha, corpus_path, corpus_sha, root, candidate, output, max_seconds=7200):
    p.need(candidate in p.CANDIDATES and type(max_seconds) is int and 0 < max_seconds <= 7200,
           "CANDIDATE_AND_BOUNDED_TIME_REQUIRED")
    protocol = p.pinned(protocol_path, protocol_sha)
    corpus = p.pinned(corpus_path, corpus_sha)
    # All actual TRAIN request/tensor/WAV evidence is checked before any fit.
    # HOLDOUT files are never opened here.
    rows, pcms = p.validate_corpus(corpus, protocol, protocol_sha, root, "train")
    output = Path(output)
    output.mkdir(exist_ok=False, mode=0o700)
    identity, ledger_path, ledger_sha = p.reserve_fit(protocol, protocol_sha, corpus_sha, candidate, output)
    counts = Counts()
    p.write_once(output / "STARTED.json", {**identity,
                 "schema": "kws-weak-intent-fit-started-v2" if p.is_recovery(protocol) else "kws-weak-intent-fit-started-v1",
                 "fit_ledger_path": ledger_path, "fit_ledger_sha256": ledger_sha,
                 "max_seconds": max_seconds, "promotion_allowed": False})
    p.write_once(output / "TRAINING_PROTOCOL.json", protocol)
    began = time.monotonic()
    trace = []
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = False
        torch.manual_seed(identity["seed"])
        rng = np.random.default_rng(identity["seed"])
        bank = acoustic.make_mel_bank(np)
        features = []
        for row in rows:
            p.need(time.monotonic() - began < max_seconds, "FIT_TIME_EXHAUSTED_NO_RETRY")
            features.append(extract_features(pcms[row["row_id"]], bank, torch, np, protocol))
        matrix = np.concatenate(features)
        mean = matrix.mean(axis=0).astype(np.float32)
        scale = np.maximum(matrix.std(axis=0), 1e-5).astype(np.float32)
        del matrix, features
        sources = sorted({r["source_id"] for r in rows})
        positive, unlabeled = {}, defaultdict(list)
        for row in rows:
            role = p.supervision_role(row, candidate)
            if role == "weak_positive_intent":
                p.need(row["source_id"] not in positive, "ONE_PLANNED_WEAK_POSITIVE_PER_SOURCE")
                positive[row["source_id"]] = row
            else:
                unlabeled[row["source_id"]].append(row)
        p.need(set(positive) == set(sources) and all(len(unlabeled[s]) == 11 for s in sources),
               "PLANNED_WEAK_POSITIVE_UNLABELED_CROSSING")
        for source in sources:
            unlabeled[source].sort(key=lambda r: (r["condition_id"], r["row_id"]))
        model = acoustic.build_model(torch)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00012, weight_decay=.001)

        def tensor(raw):
            value = extract_features(raw, bank, torch, np, protocol)
            return torch.from_numpy(((value - mean) / scale).astype(np.float32)).unsqueeze(0)

        for step in range(1, 2049):
            p.need(time.monotonic() - began < max_seconds, "FIT_TIME_EXHAUSTED_NO_RETRY")
            source = sources[(step - 1) % len(sources)]
            position = (step - 1) // len(sources)
            pos = positive[source]
            unknown = unlabeled[source][position % 11]
            p.need(p.supervision_role(unknown, candidate) == "unlabeled_speech", "UNKNOWN_ROLE_CHANGED")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            pos_logits = counts.forward("weak_positive_intent", model, tensor(augment(pcms[pos["row_id"]], rng, np)))
            non_speech = p.procedural_pcm(protocol["procedural_nonspeech"]["train_seed_base"] + step, np)
            noise_logits = counts.forward("procedural_non_speech", model, tensor(non_speech))
            left = counts.forward("unlabeled_speech", model, tensor(augment(pcms[unknown["row_id"]], rng, np)))
            right = counts.forward("unlabeled_speech", model, tensor(augment(pcms[unknown["row_id"]], rng, np)))
            pos_loss = supervised_loss(pos_logits, "weak_positive_intent", torch)
            noise_loss = supervised_loss(noise_logits, "procedural_non_speech", torch)
            consistency = consistency_loss(left, right, torch)
            loss = .5 * (pos_loss + noise_loss) + .05 * consistency
            p.need(bool(torch.isfinite(loss)), "FINITE_ACTUAL_W1_TRAINING_LOSS")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            counts.updates += 1
            if step % 64 == 0 or step in p.CHECKPOINTS:
                trace.append({"step": step, "loss": float(loss.detach()), "weak_positive_loss": float(pos_loss.detach()),
                              "procedural_nonspeech_loss": float(noise_loss.detach()),
                              "unlabeled_consistency_loss": float(consistency.detach()),
                              "unlabeled_blank_loss_calls": 0})
            if step in p.CHECKPOINTS:
                torch.save(model.state_dict(), output / ("checkpoint-%04d.pt" % step))
        p.need(counts.updates == 2048, "ACTUAL_2048_UPDATES_REQUIRED")
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(state, output / "candidate.pt")
        # Reload the actual saved final checkpoint before packing; no DEV selection.
        reloaded = acoustic.build_model(torch)
        reloaded.load_state_dict(torch.load(output / "candidate.pt", map_location="cpu", weights_only=True), strict=True)
        reloaded.eval()
        np.savez(output / "candidate.npz", mel_filters=bank, train_mean=mean, train_scale=scale,
                 **{k: v.numpy() for k, v in reloaded.state_dict().items()})
        p.write_once(output / "TRAINING_TRACE.json", {"rows": trace, "counts": counts.report(),
                                                      "holdout_pcm_opened": False, "selected_step": 2048})
        pack, parity = export(reloaded, reloaded.state_dict(), bank, mean, scale, rows, pcms, candidate,
                              output, counts, torch, np, began + max_seconds, protocol)
        manifest = {"schema": p.model_schema(protocol), "arm": protocol["arm"], "candidate": candidate,
                    "candidate_id": p.candidate_id(protocol, candidate), "keyword_id": p.CANDIDATES[candidate],
                    "training_protocol_sha256": protocol_sha, "corpus_sha256": corpus_sha,
                    **p.recovery_identity(protocol),
                    "fit_ledger_path": ledger_path, "fit_ledger_sha256": ledger_sha,
                    "global_budget_audit_sha256": protocol["global_budget_audit_sha256"],
                    "seed": identity["seed"], "selected_checkpoint_step": 2048, "actual_optimizer_updates": 2048,
                    "checkpoint_sha256": p.file_sha(output / "candidate.pt"),
                    "npz_sha256": p.file_sha(output / "candidate.npz"), "pack_sha256": p.digest(pack),
                    "pack_bytes": len(pack), "export_parity_sha256": p.file_sha(output / "EXPORT_PARITY.json"),
                    "training_trace_sha256": p.file_sha(output / "TRAINING_TRACE.json"),
                    "source_qualification_id": None, "speech_evidence_status": "UNKNOWN",
                    "synthetic_research_qualified": False, "human_gold": False, "promotion_allowed": False,
                    "holdout_pcm_opened": False, "supervision": protocol["loss"],
                    "runtime": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__}}
        p.write_once(output / "MODEL_MANIFEST.json", manifest)
        report = {"schema": "kws-weak-intent-fit-returned-v2" if p.is_recovery(protocol) else "kws-weak-intent-fit-returned-v1",
                  "arm": protocol["arm"], **p.recovery_identity(protocol), "status": "WEAK_INTENT_FIT_COMPLETE_NOT_QUALIFIED",
                  "candidate": candidate, "counts": counts.report(), "selected_step": 2048,
                  "model_manifest_sha256": p.file_sha(output / "MODEL_MANIFEST.json"),
                  "holdout_pcm_opened": False, "elapsed_seconds": time.monotonic() - began,
                  "promotion_allowed": False, "synthetic_research_qualified": False}
        p.write_once(output / "RETURNED.json", report)
        return report
    except BaseException as exc:
        p.write_once(output / "FAILED.json", {"status": "FAILED_NO_RETRY", "error_type": type(exc).__name__,
                                              "error": str(exc), "counts": counts.report(), "trace": trace,
                                              "promotion_allowed": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "corpus", "root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("protocol", "corpus"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--candidate", choices=tuple(p.CANDIDATES), required=True)
    parser.add_argument("--max-seconds", type=int, default=7200)
    args = parser.parse_args()
    report = run(args.protocol, args.protocol_sha256, args.corpus, args.corpus_sha256, args.root,
                 args.candidate, args.output, args.max_seconds)
    print(json.dumps({"status": report["status"], "counts": report["counts"], "promotion_allowed": False}))


if __name__ == "__main__":
    main()
