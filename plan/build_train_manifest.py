#!/usr/bin/env python3
"""Build a CTC-trainable manifest from a keyword-labeled manifest + audio.

The training-data audit (plan/training-data-readiness-20261222.md) found the
two main data sources unusable as-is: label-based research manifests lack a
keyword_id, and the dev-syn evaluation manifest has keyword_id but its audio
lives in a data-publish dataset dir, not beside the manifest.

This tool bridges that gap for keyword-labeled sources (e.g. dev-syn):
  * maps keyword_id -> target_ids using the keyword token sequence
  * resolves each audio path against one or more --audio-base dirs
  * emits train_ctc.py rows: {audio (absolute), target_ids, identity fields}
  * refuses rows with unknown keyword_id or missing audio (no silent skip)

Proven on 41 (2026-12-22): 20 positive rows from dev-syn -> train_ctc.py smoke
completed epoch=1 and saved a model. This is the first end-to-end proof that
retraining is executable once keyword-labeled data is available.

Usage:
    python3 plan/build_train_manifest.py \
        --labeled <manifest.jsonl> \
        --audio-base <dir> [--audio-base <dir2>] \
        --keywords <keywords.tsv> --tokens <tokens.txt> \
        --out <train-manifest.jsonl>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

# keyword_id -> token names. Matches keywords/tokens.example.txt and the
# shipped xiaowo-keywords.tsv (你好小窝 / 小窝小窝).
# keyword_id 0 = negative (no wake word) -> empty token sequence; train_ctc.py
# explicitly handles target_lengths == 0 as a blank-only sample (line 573).
DEFAULT_KEYWORD_TOKENS: dict[int, list[str]] = {
    0: [],
    1: ["ni3", "hao3", "xiao3", "wo1"],
    2: ["xiao3", "wo1", "xiao3", "wo1"],
}
IDENTITY_FIELDS = ("speaker_id", "session_id", "source_id", "room_id", "device_id")


def load_token_map(path: pathlib.Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = int(parts[1])
    return out


def keyword_tokens_from_tsv(path: pathlib.Path) -> dict[int, list[str]]:
    """Read keyword TSV: id, text, threshold, explicit-pinyin-tokens, ..."""
    out: dict[int, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 4:
            continue
        try:
            kid = int(cols[0])
        except ValueError:
            continue
        out[kid] = cols[3].split()
    return out


def resolve_audio(rel: str, bases: list[pathlib.Path]) -> pathlib.Path | None:
    p = pathlib.Path(rel)
    if p.is_absolute():
        return p.resolve() if p.exists() else None
    for base in bases:
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    return None


def build(rows: list[dict], audio_bases: list[pathlib.Path],
          token_map: dict[str, int], kw_tokens: dict[int, list[str]]) -> dict:
    errors: list[str] = []
    out: list[dict] = []
    for i, r in enumerate(rows, 1):
        kw = r.get("keyword_id")
        if kw not in kw_tokens:
            errors.append(f"row {i}: unknown keyword_id {kw!r}")
            continue
        missing = [t for t in kw_tokens[kw] if t not in token_map]
        if missing:
            errors.append(f"row {i}: tokens not in token map: {missing}")
            continue
        rel = r.get("path") or r.get("wav") or r.get("audio")
        if not isinstance(rel, str) or not rel:
            errors.append(f"row {i}: no audio path")
            continue
        audio = resolve_audio(rel, audio_bases)
        if audio is None:
            errors.append(f"row {i}: audio not found: {rel}")
            continue
        item: dict = {
            "audio": str(audio),
            "target_ids": [token_map[t] for t in kw_tokens[kw]],
        }
        for f in IDENTITY_FIELDS:
            if isinstance(r.get(f), str) and r[f]:
                item[f] = r[f]
        if r.get("id"):
            item.setdefault("session_id", r["id"])
        out.append(item)

    return {
        "schema": "kws-train-manifest-build-v1",
        "valid": not errors,
        "errors": errors,
        "rows": len(out),
        "rejected": len(rows) - len(out),
        "manifests": out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=pathlib.Path, required=True)
    parser.add_argument("--audio-base", type=pathlib.Path, action="append",
                        default=[])
    parser.add_argument("--tokens", type=pathlib.Path, required=True)
    parser.add_argument("--keywords", type=pathlib.Path, default=None,
                        help="keyword TSV (id/text/threshold/pinyin-tokens); "
                             "defaults to built-in mapping")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)

    rows = [json.loads(l) for l in args.labeled.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    token_map = load_token_map(args.tokens)
    kw_tokens = dict(DEFAULT_KEYWORD_TOKENS)
    if args.keywords:
        # Real keyword TSVs define only wake words (1/2). keyword_id 0 is the
        # negative class and is not listed, but must still map to [].
        kw_tokens.update(keyword_tokens_from_tsv(args.keywords))
    report = build(rows, args.audio_base, token_map, kw_tokens)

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
