#!/usr/bin/env python3
"""Screen HI-MIA phonetic negatives for review only. No training labels are issued.

Use python3 -m tools.codex_assets.phonetic_negative_materialize from the repo root.
The checked-in policy and vocabulary are configs/research/phonetic-negative-equivalence-v1.json
and configs/research/phonetic-competitor-v2.tokens.txt. Supply the original WAVs,
candidate and ASR JSONL, speaker split JSON and existing corpus JSONL. Use --dry-run
to validate inputs and show counts without writing the candidate report.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import unicodedata

from tools.corpus_identity import inspect_pcm16_wav, sha256_file

WAKE_TEXTS = frozenset(("你好小窝", "小窝小窝"))
POLICY = "phonetic-negative-equivalence-v1"


def normalize_asr_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return "".join(char for char in normalized
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


def contains_wake(value: str) -> bool:
    normalized = normalize_asr_text(value)
    return any(wake in normalized for wake in WAKE_TEXTS)


def read_object(path: pathlib.Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_rows(path: pathlib.Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"expected non-empty JSONL objects: {path}")
    return rows


def read_tokens(path: pathlib.Path) -> dict[str, int]:
    tokens: dict[str, int] = {}
    ids: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"invalid token row: {line}")
        name, raw_id = parts
        token_id = int(raw_id)
        if name in tokens or token_id in ids or token_id < 0:
            raise ValueError("duplicate or invalid token ID")
        tokens[name] = token_id
        ids.add(token_id)
    if tokens.get("<blk>") != 0 or sorted(ids) != list(range(len(ids))):
        raise ValueError("vocabulary must be contiguous and blank-first")
    return tokens


def materialize(
    *, policy_path: pathlib.Path, tokens_path: pathlib.Path,
    candidates_path: pathlib.Path, asr_path: pathlib.Path,
    speaker_split_path: pathlib.Path, existing_manifest_path: pathlib.Path,
) -> tuple[list[dict], dict]:
    policy = read_object(policy_path)
    if (policy.get("schema_version") != 1 or policy.get("policy") != POLICY
            or not isinstance(policy.get("asr_model_revision"), str)
            or not policy["asr_model_revision"].strip()
            or not re.fullmatch("[a-f0-9]{64}", str(policy.get("asr_model_sha256", "")))
            or policy.get("scope") != "development-only-negative-competitors"
            or policy.get("positive_acceptance") != "exact-normalized-text-v1-only"):
        raise ValueError("phonetic-negative policy identity mismatch")
    cases: dict[str, dict] = {}
    vocabulary = read_tokens(tokens_path)
    for case in policy.get("cases", []):
        if not isinstance(case, dict):
            raise ValueError("phonetic case must be an object")
        official = case.get("official_text")
        aliases = case.get("accepted_asr_text")
        names = case.get("tokens")
        minimum = case.get("minimum_rows")
        if (not isinstance(official, str) or not normalize_asr_text(official)
                or official in cases or contains_wake(official)
                or not isinstance(aliases, list) or not aliases
                or not isinstance(names, list) or not names
                or type(minimum) is not int or minimum < 1):
            raise ValueError("invalid negative-only phonetic case")
        if (any(not isinstance(value, str) or not normalize_asr_text(value)
                or contains_wake(value) for value in aliases)
                or any(not isinstance(name, str) or name not in vocabulary
                       or vocabulary[name] == 0 for name in names)):
            raise ValueError("phonetic case aliases or tokens are invalid")
        for wake in (("ni3", "hao3", "xiao3", "wo1"),
                     ("xiao3", "wo1", "xiao3", "wo1")):
            if any(tuple(names[index:index + 4]) == wake
                   for index in range(max(0, len(names) - 3))):
                raise ValueError("negative phonetic case contains a full wake target")
        cases[official] = case
    if not cases:
        raise ValueError("phonetic policy has no negative cases")
    split = read_object(speaker_split_path)
    for field in ("train_speakers", "holdout_speakers"):
        if (not isinstance(split.get(field), list) or not split[field]
                or not all(isinstance(item, str) and item.strip() for item in split[field])):
            raise ValueError("speaker split requires two non-empty lists of IDs")
    train_speakers = set(split.get("train_speakers", []))
    holdout_speakers = set(split.get("holdout_speakers", []))
    if not train_speakers or train_speakers & holdout_speakers:
        raise ValueError("speaker split is missing or overlapping")
    existing = read_rows(existing_manifest_path)
    for row in existing:
        for field in ("file_sha256", "pcm_sha256"):
            if field == "pcm_sha256" and field not in row:
                continue
            if not isinstance(row.get(field), str) or not re.fullmatch("[a-f0-9]{64}", row[field]):
                raise ValueError(f"invalid existing manifest {field}")
    existing_wavs = {row["file_sha256"] for row in existing}
    used_pcm = {row["pcm_sha256"] for row in existing if "pcm_sha256" in row}
    review_sha = sha256_file(asr_path)
    policy_sha = sha256_file(policy_path)
    reviews = read_rows(asr_path)
    candidates = read_rows(candidates_path)
    for row in reviews + candidates:
        if not isinstance(row.get("source_id"), str) or not row["source_id"].strip():
            raise ValueError("missing source ID")
    by_source = {row["source_id"]: row for row in reviews}
    if len(reviews) != len(by_source):
        raise ValueError("duplicate ASR source ID")
    if len(candidates) != len(reviews):
        raise ValueError("ASR review does not cover all candidates")
    accepted: list[dict] = []
    counts: collections.Counter[str] = collections.Counter()
    recordings: set[str] = set()
    for source in candidates:
        source_id = source.get("source_id")
        receipt = by_source.pop(source_id, None)
        audio = pathlib.Path(str(source.get("audio_path", "")))
        digest = source.get("file_sha256")
        if (not isinstance(source.get("recording"), str) or not source["recording"].strip()
                or source["recording"] in recordings
                or source.get("usage_class") not in ("research-only", "research-only-cc-by-sa-4.0")
                or receipt is None or not isinstance(receipt.get("asr_text"), str)
                or receipt.get("usage_class") != source["usage_class"]
                or receipt.get("schema_version") != 1
                or receipt.get("evidence_class") != "qwen3-asr-himia-competitor-screen-v1"
                or receipt.get("source_id") != source_id
                or receipt.get("recording") != source.get("recording")
                or receipt.get("kind") != "confusable"
                or receipt.get("keyword_id") is not None
                or source.get("kind") != "confusable"
                or source.get("keyword_id") is not None
                or source.get("speaker_id") not in train_speakers
                or source.get("speaker_id") in holdout_speakers
                or not audio.is_file() or not isinstance(digest, str)
                or receipt.get("file_sha256") != digest
                or receipt.get("intended_text") != source.get("text")
                or receipt.get("asr_model_revision") != policy.get("asr_model_revision")
                or receipt.get("asr_model_sha256") != policy.get("asr_model_sha256")):
            raise ValueError("candidate, WAV, ASR or speaker identity mismatch")
        recordings.add(source["recording"])
        measured = inspect_pcm16_wav(audio)
        if measured["file_sha256"] != digest:
            raise ValueError("candidate WAV identity mismatch")
        case = cases.get(str(source.get("text")))
        if case is None:
            continue
        observed = normalize_asr_text(str(receipt.get("asr_text", "")))
        exact = observed == normalize_asr_text(str(source.get("text", "")))
        if receipt.get("verdict") != ("accepted" if exact else "rejected"):
            raise ValueError("ASR exact verdict differs from transcript")
        if observed not in {normalize_asr_text(value) for value in case["accepted_asr_text"]}:
            continue
        if digest in existing_wavs or measured["pcm_sha256"] in used_pcm:
            raise ValueError("training WAV overlap or duplicate")
        used_pcm.add(measured["pcm_sha256"])
        accepted.append({
            "recording": source["recording"], "pcm_sha256": measured["pcm_sha256"],
            "evidence_class": "phonetic-negative-research-candidate-v1",
            "ctc_training_allowed": False, "qualification_allowed": False,
            "proposed_token_ids": [vocabulary[name] for name in case["tokens"]],
            "keyword_id": None, "kind": "confusable",
            "speaker_id": "himia-" + source["speaker_id"],
            "session_id": source.get("session_id"), "source_id": source_id,
            "file_sha256": digest, "official_text": source["text"],
            "observed_asr_text": receipt["asr_text"],
            "asr_exact_verdict": receipt.get("verdict"),
            "phonetic_negative_policy": POLICY,
            "phonetic_negative_policy_sha256": policy_sha,
            "asr_review_sha256": review_sha,
            "usage_class": source.get("usage_class"),
        })
        counts[source["text"]] += 1
    if by_source:
        raise ValueError("ASR review has unmatched recordings")
    if any(counts[text] < case["minimum_rows"] for text, case in cases.items()):
        raise ValueError(f"phonetic case below minimum: {dict(counts)}")
    summary = {
        "accepted": len(accepted), "by_official_text": dict(counts),
        "existing_pcm_coverage_complete": all("pcm_sha256" in row for row in existing),
        "ctc_training_allowed": False, "qualification_allowed": False,
        "policy_sha256": policy_sha,
        "tokens_sha256": sha256_file(tokens_path),
        "candidates_sha256": sha256_file(candidates_path),
        "asr_review_sha256": review_sha,
        "speaker_split_sha256": sha256_file(speaker_split_path),
        "existing_manifest_sha256": sha256_file(existing_manifest_path),
    }
    return accepted, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=pathlib.Path)
    parser.add_argument("--tokens", required=True, type=pathlib.Path)
    parser.add_argument("--candidates", required=True, type=pathlib.Path)
    parser.add_argument("--asr-review", required=True, type=pathlib.Path)
    parser.add_argument("--speaker-split", required=True, type=pathlib.Path)
    parser.add_argument("--existing-manifest", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows, summary = materialize(
        policy_path=args.policy, tokens_path=args.tokens,
        candidates_path=args.candidates, asr_path=args.asr_review,
        speaker_split_path=args.speaker_split,
        existing_manifest_path=args.existing_manifest,
    )
    if not args.dry_run:
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        summary["manifest_sha256"] = sha256_file(args.output)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
