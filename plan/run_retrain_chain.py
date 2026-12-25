#!/usr/bin/env python3
"""One-shot post-unlock retrain chain — preflight -> train -> export -> four gates.

This is the orchestration layer for the *already-unlocked* real retrain. It
does NOT create training labels, bypass `tools/asr_source_resolver.py`, or
promote a model: those are reviewed control-plane decisions that must happen
before this script is invoked (see plan/train-root-proposal-20261224.md).

Steps (each verdict delegated to its owning module; any failure stops the chain):
  1. plan/training_label_source_preflight.py  (optional, when reviews/consensus given)
  2. plan/build_train_manifest.py             (labeled JSONL -> CTC manifest)
  3. plan/training_data_audit.py              (must be verdict=READY)
  4. training/train_ctc.py                    (CPU torch -> checkpoint)
  5. training/export_model.py                 (checkpoint -> KWSP .kwm)
  6. plan/run_ctc_c_far_chain.py              (C runtime sealed FAR chain)
  7. plan/retrain_acceptance.py               (four gates + candidate model binding)

The candidate model SHA from step 6's summary is automatically forwarded to
step 7's `--expected-model-sha256`, so a stale gate57 report cannot be
accidentally aggregated into a post-retrain acceptance verdict.

Usage:
    python3 plan/run_retrain_chain.py \
        --labeled <labeled.jsonl> --train-audio-base <train-wavs> \
        --tokens keywords/tokens.example.txt --keywords keywords.tsv \
        --sealed-manifest <sealed-manifest.jsonl> --sealed-wav-root <wav-flat> \
        --runtime <build>/kws_raw_stream --out-dir <run-out> \
        [--evidence-dir <KWS_ASR_EVIDENCE_DIR>] \
        --joint-report <joint.json> --isolation-report <isolation.json> \
        --split-report <split.json> --record <record.json>
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plan"))

import export_ctc_c_events as ecce  # noqa: E402

SCHEMA = "kws-retrain-chain-v1"
PREFLIGHT_NAME = "preflight-report.json"
TRAIN_MANIFEST_NAME = "train-manifest.jsonl"
AUDIT_NAME = "training-data-audit.json"
CHECKPOINT_NAME = "checkpoint.pt"
MODEL_NAME = "model.kwm"
FAR_CHAIN_DIR = "far-chain"
ACCEPTANCE_NAME = "acceptance.json"
SUMMARY_NAME = "chain-summary.json"


def _subprocess_runner(argv: list[str], *, env: dict | None = None) -> str:
    proc = subprocess.run([sys.executable, *argv], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"step failed (rc={proc.returncode}): {tail}")
    return proc.stdout


def _read_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_chain(labeled: pathlib.Path, train_audio_base: pathlib.Path,
              tokens: pathlib.Path, keywords: pathlib.Path,
              sealed_manifest: pathlib.Path, sealed_wav_root: pathlib.Path,
              runtime: pathlib.Path, out_dir: pathlib.Path, *,
              reviews: pathlib.Path | None = None,
              consensus: pathlib.Path | None = None,
              joint_report: pathlib.Path | None = None,
              isolation_report: pathlib.Path | None = None,
              split_report: pathlib.Path | None = None,
              record: pathlib.Path | None = None,
              gates: pathlib.Path | None = None,
              evidence_dir: pathlib.Path | str | None = None,
              epochs: int = 30, threshold: float = 0.001,
              target_far: float = 0.10, checkpoints_only: bool = False,
              runner=_subprocess_runner) -> dict:
    inputs = {
        "labeled": labeled, "train-audio-base": train_audio_base,
        "tokens": tokens, "keywords": keywords,
        "sealed-manifest": sealed_manifest, "sealed-wav-root": sealed_wav_root,
        "runtime": runtime,
    }
    if reviews is not None:
        inputs["reviews"] = reviews
    if consensus is not None:
        inputs["consensus"] = consensus
    errors = [f"{label} missing: {path}" for label, path in inputs.items()
              if not path.exists()]
    gates = gates or (ROOT / "plan" / "gates.json")
    if not gates.exists():
        errors.append(f"gates missing: {gates}")
    if errors:
        return {"schema": SCHEMA, "valid": False, "errors": errors,
                "steps": [], "artifacts": {}}

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "train_manifest": str(out_dir / TRAIN_MANIFEST_NAME),
        "audit": str(out_dir / AUDIT_NAME),
        "checkpoint": str(out_dir / CHECKPOINT_NAME),
        "model": str(out_dir / MODEL_NAME),
        "far_chain_summary": str(out_dir / FAR_CHAIN_DIR / SUMMARY_NAME),
        "acceptance": str(out_dir / ACCEPTANCE_NAME),
        "summary": str(out_dir / SUMMARY_NAME),
    }
    steps: list[str] = []
    summary = {"schema": SCHEMA, "valid": False, "errors": errors,
               "steps": steps, "artifacts": artifacts}
    child_env = os.environ.copy()
    if evidence_dir is not None:
        child_env["KWS_ASR_EVIDENCE_DIR"] = str(evidence_dir)
    if runner is _subprocess_runner:
        def runner(argv):  # noqa: F811 - bind the live resolver store to every step
            return _subprocess_runner(argv, env=child_env)

    def fail(msg: str) -> dict:
        errors.append(msg)
        summary["errors"] = errors
        (out_dir / SUMMARY_NAME).write_bytes(
            (json.dumps(summary, ensure_ascii=False, indent=2,
                        sort_keys=True) + "\n").encode("utf-8"))
        return summary

    try:
        # 1. Label source preflight (delegates to authoritative validators).
        if reviews is not None or consensus is not None:
            argv = [str(ROOT / "plan" / "training_label_source_preflight.py"),
                    "--gates", str(gates),
                    "--out", str(out_dir / PREFLIGHT_NAME)]
            if reviews is not None:
                argv += ["--reviews", str(reviews)]
            if consensus is not None:
                argv += ["--consensus", str(consensus)]
            if evidence_dir is not None:
                argv += ["--evidence-dir", str(evidence_dir)]
            runner(argv)
            steps.append("training_label_source_preflight")
            artifacts["preflight"] = str(out_dir / PREFLIGHT_NAME)
            preflight = _read_json(out_dir / PREFLIGHT_NAME)
            if preflight.get("valid") is not True:
                return fail("label source preflight did not pass: "
                            f"{preflight.get('blockers', [])[:3]}")

        # 2. CTC training manifest from labeled JSONL.
        runner([str(ROOT / "plan" / "build_train_manifest.py"),
                "--labeled", str(labeled), "--audio-base", str(train_audio_base),
                "--tokens", str(tokens), "--keywords", str(keywords),
                "--out", str(out_dir / TRAIN_MANIFEST_NAME)])
        steps.append("build_train_manifest")

        # 3. Readiness audit (descriptive classification; READY required here).
        runner([str(ROOT / "plan" / "training_data_audit.py"),
                "--manifest", str(out_dir / TRAIN_MANIFEST_NAME),
                "--audio-base", str(train_audio_base),
                "--out", str(out_dir / AUDIT_NAME)])
        steps.append("training_data_audit")
        audit = _read_json(out_dir / AUDIT_NAME)
        if audit.get("verdict") != "READY" or audit.get("trainable") is not True:
            return fail(f"training manifest not READY: verdict={audit.get('verdict')!r}")

        # 4. CTC training.
        runner([str(ROOT / "training" / "train_ctc.py"),
                "--manifest", str(out_dir / TRAIN_MANIFEST_NAME),
                "--tokens", str(tokens), "--keywords", str(keywords),
                "--output", str(out_dir / CHECKPOINT_NAME),
                "--epochs", str(epochs)])
        steps.append("train_ctc")

        # 5. KWSP export.
        runner([str(ROOT / "training" / "export_model.py"),
                "--checkpoint", str(out_dir / CHECKPOINT_NAME),
                "--tokens", str(tokens),
                "--output", str(out_dir / MODEL_NAME)])
        steps.append("export_model")

        # 6. C-runtime sealed FAR chain (dual binding).
        runner([str(ROOT / "plan" / "run_ctc_c_far_chain.py"),
                "--model", str(out_dir / MODEL_NAME),
                "--tokens", str(tokens), "--keywords", str(keywords),
                "--manifest", str(sealed_manifest),
                "--wav-root", str(sealed_wav_root),
                "--runtime", str(runtime),
                "--out-dir", str(out_dir / FAR_CHAIN_DIR),
                "--threshold", str(threshold),
                "--target-far", str(target_far)]
               + (["--checkpoints-only"] if checkpoints_only else []))
        steps.append("run_ctc_c_far_chain")
        far_summary = _read_json(out_dir / FAR_CHAIN_DIR / SUMMARY_NAME)
        if far_summary.get("valid") is not True:
            return fail("sealed FAR chain did not pass: "
                        f"{far_summary.get('errors', [])[:3]}")
        model_sha = far_summary.get("model_sha256")

        # 7. Four-gate acceptance with candidate model identity binding.
        rec = record or (out_dir / "record.json")
        if not rec.exists():
            rec.write_bytes(b"{}\n")
        acceptance_argv = [str(ROOT / "plan" / "retrain_acceptance.py"),
                           "--joint-report", str(joint_report) if joint_report else "",
                           "--isolation-report", str(isolation_report) if isolation_report else "",
                           "--split-report", str(split_report) if split_report else "",
                           "--sealed-far-report",
                           str(out_dir / FAR_CHAIN_DIR / "far-curve.json"),
                           "--record", str(rec), "--gates", str(gates),
                           "--expected-model", ecce.MODEL_NAME,
                           "--expected-model-sha256", str(model_sha or ""),
                           "--out", str(out_dir / ACCEPTANCE_NAME)]
        runner(acceptance_argv)
        steps.append("retrain_acceptance")
        acceptance = _read_json(out_dir / ACCEPTANCE_NAME)
        if acceptance.get("valid") is not True:
            return fail("four-gate acceptance did not pass: "
                        f"{acceptance.get('errors', [])[:3]}")
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        return fail(str(exc))

    summary["valid"] = True
    summary["model_sha256"] = model_sha
    summary["expected_model"] = ecce.MODEL_NAME
    (out_dir / SUMMARY_NAME).write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2,
                    sort_keys=True) + "\n").encode("utf-8"))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=pathlib.Path, required=True)
    parser.add_argument("--train-audio-base", type=pathlib.Path, required=True)
    parser.add_argument("--tokens", type=pathlib.Path, required=True)
    parser.add_argument("--keywords", type=pathlib.Path, required=True)
    parser.add_argument("--sealed-manifest", type=pathlib.Path, required=True)
    parser.add_argument("--sealed-wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--runtime", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--reviews", type=pathlib.Path, default=None)
    parser.add_argument("--consensus", type=pathlib.Path, default=None)
    parser.add_argument("--evidence-dir", type=pathlib.Path, default=None,
                        help="KWS_ASR_EVIDENCE_DIR holding pinned train-root archives")
    parser.add_argument("--joint-report", type=pathlib.Path, default=None)
    parser.add_argument("--isolation-report", type=pathlib.Path, default=None)
    parser.add_argument("--split-report", type=pathlib.Path, default=None)
    parser.add_argument("--record", type=pathlib.Path, default=None)
    parser.add_argument("--gates", type=pathlib.Path,
                        default=ROOT / "plan" / "gates.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--target-far", type=float, default=0.10)
    parser.add_argument("--checkpoints-only", action="store_true")
    args = parser.parse_args(argv)
    report = run_chain(
        args.labeled, args.train_audio_base, args.tokens, args.keywords,
        args.sealed_manifest, args.sealed_wav_root, args.runtime, args.out_dir,
        reviews=args.reviews, consensus=args.consensus,
        evidence_dir=args.evidence_dir,
        joint_report=args.joint_report, isolation_report=args.isolation_report,
        split_report=args.split_report, record=args.record,
        gates=args.gates, epochs=args.epochs, threshold=args.threshold,
        target_far=args.target_far, checkpoints_only=args.checkpoints_only)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
