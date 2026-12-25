#!/usr/bin/env python3
"""Convert synthetic_audio dataset-index.jsonl to a CTC-trainable manifest.

The reviewed-data lane (plan/build_train_manifest.py) requires keyword_id and
maps it to a fixed wake-token sequence. Synthetic families are richer: they
already carry explicit token sequences for positives, confusables and random
negatives. This tool preserves those sequences verbatim, so hard negatives stay
hard instead of collapsing to keyword_id 0 / blank-only.

Output rows are compatible with training/train_ctc.py under the explicit
--synthetic-contract-test-only diagnostic lane. They are NOT product evidence:
the generated audio is tone-rendered, not human-reviewed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plan"))

from build_train_manifest import load_token_map  # noqa: E402


def build(rows: list[dict], token_map: dict[str, int], *, split: str,
          index_dir: pathlib.Path, limit: int | None = None) -> dict:
    errors: list[str] = []
    out: list[dict] = []
    for i, raw in enumerate(rows, 1):
        if str(raw.get("split")) != split:
            continue
        if limit is not None and len(out) >= limit:
            break
        tokens = raw.get("tokens")
        if not isinstance(tokens, list) or any(not isinstance(t, str) for t in tokens):
            errors.append(f"row {i}: tokens must be a list of strings")
            continue
        unknown = [t for t in tokens if t not in token_map]
        if unknown:
            errors.append(f"row {i}: tokens not in token map: {unknown}")
            continue
        want = [token_map[t] for t in tokens]
        got = raw.get("target_ids")
        if got != want:
            errors.append(f"row {i}: target_ids differ from tokens ({got!r} != {want!r})")
            continue
        rel = raw.get("path")
        if not isinstance(rel, str) or not rel:
            errors.append(f"row {i}: no audio path")
            continue
        audio = pathlib.Path(rel)
        if not audio.is_absolute():
            audio = (index_dir / audio).resolve()
        if not audio.exists():
            errors.append(f"row {i}: audio not found: {audio}")
            continue
        family = str(raw.get("family_id") or f"row-{i}")
        variant = raw.get("variant")
        item = {
            "audio": str(audio.resolve()),
            "target_ids": want,
            "source_id": f"synthetic:{family}",
            "speaker_id": f"synthetic-{raw.get('kind', 'unknown')}",
            "session_id": f"{family}:v{variant}",
            "room_id": "synthetic",
            "device_id": "sim",
            "split": split,
            "kind": str(raw.get("kind", "unknown")),
            "family_id": family,
            "variant": variant,
        }
        if raw.get("keyword_id") is not None:
            item["keyword_id"] = int(raw["keyword_id"])
        out.append(item)
    return {
        "schema": "synthetic-train-manifest-build-v1",
        "valid": not errors,
        "errors": errors,
        "split": split,
        "rows": len(out),
        "rejected": len(errors),
        "manifests": out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=pathlib.Path, required=True,
                        help="dataset-index.jsonl from training/synthetic_audio.py")
    parser.add_argument("--tokens", type=pathlib.Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=None,
                        help="diagnostic row cap; never use for promotion")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in args.index.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    report = build(rows, load_token_map(args.tokens), split=args.split,
                   index_dir=args.index.parent.resolve(), limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        ("\n".join(json.dumps(m, ensure_ascii=False, sort_keys=True)
                   for m in report["manifests"]) + "\n").encode("utf-8")
    )
    summary = {k: v for k, v in report.items() if k != "manifests"}
    summary["out"] = str(args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
