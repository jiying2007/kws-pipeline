#!/usr/bin/env python3
"""Training environment readiness check.

Prior rounds wrongly concluded retraining was blocked by "no GPU". The actual
trainer (training/train_ctc.py) is CPU-only: it forces deterministic single-
thread CPU env (OMP_NUM_THREADS=1 etc.) and never calls .cuda()/.to(device).
A CUDA GPU is irrelevant. The only hard requirement is a Python env with a
CPU build of torch.

This tool makes the readiness verdict executable and falsifiable:
  * torch importable and version >= MIN_TORCH
  * no CUDA requirement (reported, never gated)
  * trainer import succeeds (catches missing transitive deps)
  * required training assets exist (tokens, keywords, manifest)

Run with the target interpreter, e.g.:
    .venv-kws44/bin/python plan/training_env_check.py \
        --tokens keywords/tokens.example.txt \
        --keywords research/model_comparison/keywords.example.json \
        --manifest build/iteration-dev-syn/manifest.jsonl
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys

MIN_TORCH = (2, 0)


def _parse_version(v: str) -> tuple[int, ...]:
    core = v.split("+")[0]
    parts = []
    for p in core.split(".")[:3]:
        try:
            parts.append(int(p))
        except ValueError:
            break
    return tuple(parts)


def check(tokens: pathlib.Path | None, keywords: pathlib.Path | None,
          manifests: list[pathlib.Path]) -> dict:
    errors: list[str] = []
    checks: dict[str, bool] = {}
    info: dict = {"python": sys.version.split()[0]}

    # 1. torch import + version
    try:
        torch = importlib.import_module("torch")
        ver = str(torch.__version__)
        info["torch_version"] = ver
        info["cuda_available"] = bool(
            getattr(torch.cuda, "is_available", lambda: False)())
        parsed = _parse_version(ver)
        checks["torch"] = parsed >= MIN_TORCH
        if not checks["torch"]:
            errors.append(f"torch {ver} < required {'.'.join(map(str, MIN_TORCH))}")
    except Exception as exc:  # noqa: BLE001
        checks["torch"] = False
        info["torch_version"] = None
        errors.append(f"torch import failed: {type(exc).__name__}: {exc}")

    # 2. trainer import (transitive deps). CPU-only: no CUDA gate.
    try:
        root = pathlib.Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "training"))
        importlib.import_module("train_ctc")
        checks["trainer_import"] = True
    except Exception as exc:  # noqa: BLE001
        checks["trainer_import"] = False
        errors.append(f"trainer import failed: {type(exc).__name__}: {exc}")

    # 3. assets
    for label, path in (("tokens", tokens), ("keywords", keywords)):
        if path is None:
            checks[label] = False
            errors.append(f"{label} not provided")
        else:
            checks[label] = path.exists()
            if not checks[label]:
                errors.append(f"{label} missing: {path}")
    checks["manifest"] = bool(manifests) and all(p.exists() for p in manifests)
    if not checks["manifest"]:
        missing = [str(p) for p in manifests if not p.exists()]
        errors.append(f"manifest missing: {missing or 'none provided'}")
    info["manifests"] = [str(p) for p in manifests]

    info["cuda_is_gating"] = False  # documented: CPU-only trainer

    return {
        "schema": "kws-training-env-check-v1",
        "valid": not errors,
        "errors": errors,
        "checks": checks,
        "info": info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=pathlib.Path)
    parser.add_argument("--keywords", type=pathlib.Path)
    parser.add_argument("--manifest", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    report = check(args.tokens, args.keywords, args.manifest)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes((text + "\n").encode("utf-8"))
    print(text)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
