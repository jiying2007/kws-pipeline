#!/usr/bin/env python3
"""One-command sealed FAR acceptance chain — export -> curve -> gate.

Chains the authoritative tools so any sealed corpus can be scored reproducibly:
  1. plan/export_negative_events.py  (raw per-event export via frozen ONNX models)
  2. plan/negative57_far_curve.py    (FAR-vs-threshold curve, single stats impl)
  3. plan/sealed_far_gate.py         (bind curve to qualification gates)

Every verdict is delegated to the owning module; this tool never re-derives a
status. It also verifies the curve's source_events_sha256 actually binds the
exported events file (no cross-run artifact swap). A failing gate returns
non-zero with the honest blockers, never a silent green.

Usage:
    python3 plan/run_sealed_far_chain.py \
        --manifest <sealed-manifest.jsonl> \
        --wav-root <wav-flat> \
        --model-root <iford-gate57> \
        --out-dir <chain-out> \
        --target-far 0.10 --checkpoints-only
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
import sealed_far_gate as sfg  # noqa: E402

EVENTS_NAME = "negative-events.json"
CURVE_NAME = "far-curve.json"
GATE_NAME = "sealed-far-gate.json"
SUMMARY_NAME = "chain-summary.json"


def check_binding(curve: dict, events_data: dict) -> bool:
    """Reproduce the authoritative digest formula from build_curve (binding only)."""
    digest = hashlib.sha256(
        json.dumps(events_data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return curve.get("source_events_sha256") == digest


def _subprocess_runner(argv: list[str]) -> str:
    proc = subprocess.run([sys.executable, *argv], capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"step failed (rc={proc.returncode}): {tail}")
    return proc.stdout


def run_chain(manifest: pathlib.Path, wav_root: pathlib.Path,
              model_root: pathlib.Path, out_dir: pathlib.Path, *,
              target_far: float = 0.10, gates: dict,
              checkpoints_only: bool = False,
              runner=_subprocess_runner) -> dict:
    errors: list[str] = []
    for label, path in (("manifest", manifest), ("wav-root", wav_root),
                        ("model-root", model_root)):
        if not path.exists():
            errors.append(f"{label} missing: {path}")
    if errors:
        return {"schema": "kws-sealed-far-chain-v1", "valid": False,
                "errors": errors, "steps": [], "artifacts": {}}

    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / EVENTS_NAME
    curve_path = out_dir / CURVE_NAME
    gate_path = out_dir / GATE_NAME
    summary_path = out_dir / SUMMARY_NAME
    artifacts = {"events": str(events_path), "curve": str(curve_path),
                 "gate": str(gate_path), "summary": str(summary_path)}
    steps = ["export_negative_events", "negative57_far_curve", "sealed_far_gate"]
    try:
        runner([str(ROOT / "plan" / "export_negative_events.py"),
                "--manifest", str(manifest), "--wav-root", str(wav_root),
                "--model-root", str(model_root), "--out", str(events_path)])
        curve_argv = [str(ROOT / "plan" / "negative57_far_curve.py"),
                      "--events", str(events_path), "--out", str(curve_path),
                      "--target-far", str(target_far)]
        if checkpoints_only:
            curve_argv.append("--checkpoints-only")
        runner(curve_argv)
    except RuntimeError as exc:
        errors.append(str(exc))
        report = {"schema": "kws-sealed-far-chain-v1", "valid": False,
                  "errors": errors, "steps": steps, "artifacts": artifacts}
        summary_path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2,
                                             sort_keys=True) + "\n").encode("utf-8"))
        return report

    events_data = conv.load_events(events_path)
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    if not check_binding(curve, events_data):
        errors.append("curve source_events_sha256 does not bind exported events")
    gate = sfg.check(curve, gates)
    errors.extend(gate["errors"])
    report = {
        "schema": "kws-sealed-far-chain-v1",
        "valid": not errors,
        "errors": errors,
        "steps": steps,
        "artifacts": artifacts,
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
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--wav-root", type=pathlib.Path, required=True)
    parser.add_argument("--model-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--target-far", type=float, default=0.10)
    parser.add_argument("--gates", type=pathlib.Path,
                        default=ROOT / "plan" / "gates.json")
    parser.add_argument("--checkpoints-only", action="store_true")
    args = parser.parse_args(argv)
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    report = run_chain(args.manifest, args.wav_root, args.model_root,
                       args.out_dir, target_far=args.target_far, gates=gates,
                       checkpoints_only=args.checkpoints_only)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
