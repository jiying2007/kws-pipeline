#!/usr/bin/env python3
"""One-command C-runtime sealed FAR chain — export -> curve -> gate.

Complements plan/run_sealed_far_chain.py (which is pinned to the frozen gate57
ONNX models). A retrained TinyStreamingRNN CTC model is deployed as a KWSP
.kwm package and scored by the product C runtime, so its sealed FAR evidence
must come from the C runtime path:

  1. plan/export_ctc_c_events.py   (KWSP detections -> kws-negative57-events-v1)
  2. plan/negative57_far_curve.py  (FAR-vs-threshold curve, single stats impl)
  3. plan/sealed_far_gate.py       (bind curve to qualification gates)

Every verdict is delegated to the owning module; this tool never re-derives a
status. It verifies two bindings against cross-run artifact swaps:
  - curve.source_events_sha256 == sha256(exported events)
  - curve.models[ctc_c_runtime].model_sha256 == sha256(model.kwm)
A failing gate returns non-zero with the honest blockers, never a silent green.

Usage:
    python3 plan/run_ctc_c_far_chain.py \
        --model model.kwm --tokens keywords/tokens.example.txt \
        --keywords keywords.tsv --manifest sealed-manifest.jsonl \
        --wav-root <wav-flat> --runtime <build>/kws_raw_stream \
        --out-dir <chain-out> --target-far 0.10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plan"))

import convert_negative57_events as conv  # noqa: E402
import export_ctc_c_events as ecce  # noqa: E402
import run_sealed_far_chain as rsfc  # noqa: E402
import sealed_far_gate as sfg  # noqa: E402

EVENTS_NAME = "ctc-c-negative-events.json"
CURVE_NAME = "far-curve.json"
GATE_NAME = "sealed-far-gate.json"
SUMMARY_NAME = "chain-summary.json"


def check_model_binding(curve: dict, model_sha256: str) -> bool:
    """Verify the curve's model identity is the KWSP package under test."""
    models = curve.get("models")
    if not isinstance(models, dict):
        return False
    verdict = models.get(ecce.MODEL_NAME)
    return (isinstance(verdict, dict)
            and verdict.get("model_sha256") == model_sha256)


def _subprocess_runner(argv: list[str]) -> str:
    proc = subprocess.run([sys.executable, *argv], capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"step failed (rc={proc.returncode}): {tail}")
    return proc.stdout


def run_chain(manifest: pathlib.Path, wav_root: pathlib.Path,
              model: pathlib.Path, tokens: pathlib.Path,
              keywords: pathlib.Path, runtime: pathlib.Path,
              out_dir: pathlib.Path, *, threshold: float = 0.001,
              target_far: float = 0.10, gates: dict,
              checkpoints_only: bool = False,
              runner=_subprocess_runner) -> dict:
    inputs = {"manifest": manifest, "wav-root": wav_root, "model": model,
              "tokens": tokens, "keywords": keywords, "runtime": runtime}
    errors = [f"{label} missing: {path}" for label, path in inputs.items()
              if not path.exists()]
    if errors:
        return {"schema": "kws-ctc-c-sealed-far-chain-v1", "valid": False,
                "errors": errors, "steps": [], "artifacts": {}}

    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / EVENTS_NAME
    curve_path = out_dir / CURVE_NAME
    gate_path = out_dir / GATE_NAME
    summary_path = out_dir / SUMMARY_NAME
    artifacts = {"events": str(events_path), "curve": str(curve_path),
                 "gate": str(gate_path), "summary": str(summary_path)}
    steps = ["export_ctc_c_events", "negative57_far_curve", "sealed_far_gate"]
    try:
        runner([str(ROOT / "plan" / "export_ctc_c_events.py"),
                "--model", str(model), "--tokens", str(tokens),
                "--keywords", str(keywords), "--manifest", str(manifest),
                "--wav-root", str(wav_root), "--runtime", str(runtime),
                "--threshold", str(threshold), "--out", str(events_path)])
        curve_argv = [str(ROOT / "plan" / "negative57_far_curve.py"),
                      "--events", str(events_path), "--out", str(curve_path),
                      "--target-far", str(target_far)]
        if checkpoints_only:
            curve_argv.append("--checkpoints-only")
        runner(curve_argv)
    except RuntimeError as exc:
        errors.append(str(exc))
        report = {"schema": "kws-ctc-c-sealed-far-chain-v1", "valid": False,
                  "errors": errors, "steps": steps, "artifacts": artifacts}
        summary_path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2,
                                             sort_keys=True) + "\n").encode("utf-8"))
        return report

    events_data = conv.load_events(events_path)
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    if not rsfc.check_binding(curve, events_data):
        errors.append("curve source_events_sha256 does not bind exported events")
    if not check_model_binding(curve, model_sha256):
        errors.append("curve model_sha256 does not bind the KWSP model")
    gate = sfg.check(curve, gates)
    errors.extend(gate["errors"])
    report = {
        "schema": "kws-ctc-c-sealed-far-chain-v1",
        "valid": not errors,
        "errors": errors,
        "steps": steps,
        "artifacts": artifacts,
        "model_sha256": model_sha256,
        "exposure_hours": gate["exposure_hours"],
        "models_checked": gate["models_checked"],
        "ready_for_acceptance": not errors,
    }
    gate_path.write_bytes((json.dumps(gate, ensure_ascii=False, indent=2,
                                      sort_keys=True) + "\n").encode("utf-8"))
    summary_path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2,
                                         sort_keys=True) + "\n").encode("utf-8"))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--tokens", type=pathlib.Path, required=True)
    parser.add_argument("--keywords", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--runtime", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--target-far", type=float, default=0.10)
    parser.add_argument("--gates", type=pathlib.Path,
                        default=ROOT / "plan" / "gates.json")
    parser.add_argument("--checkpoints-only", action="store_true")
    args = parser.parse_args(argv)
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    report = run_chain(
        args.manifest, args.wav_root, args.model, args.tokens,
        args.keywords, args.runtime, args.out_dir,
        threshold=args.threshold, target_far=args.target_far,
        gates=gates, checkpoints_only=args.checkpoints_only)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
