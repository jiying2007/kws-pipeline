"""Small, fail-closed primitives for the new synthetic-only study.

These schemas do not grant old G1/G3 or product promotion permissions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re

CANDIDATES = ("MERO", "VOSEN")
CONDITIONS = ("MERO", "VOSEN", "MIRO", "NERO", "MEMO", "BOSEN_S",
              "BOSEN_Z", "VOZEN", "OPEN_HEY", "OPEN_PLAIN", "HEY", "PARTIAL")
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
ROLES = ("confirmation", "train", "development", "calibration", "locked_test")


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def object_hash(value):
    return digest(canonical(value))


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) and value != "0" * 64


def unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        need(key not in value, "DUPLICATE_JSON_KEY")
        value[key] = item
    return value


def read_json(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "REGULAR_JSON_FILE_REQUIRED")
    return json.loads(path.read_bytes(), object_pairs_hook=unique_pairs,
                      parse_constant=lambda _: need(False, "NONFINITE_JSON"))


def write_once(path, value):
    path = Path(path)
    with path.open("xb") as handle:
        handle.write(canonical(value) + b"\n")


def member(root, name, expected=None, limit=64 * 1024 * 1024):
    need(isinstance(name, str) and bool(name) and "\\" not in name, "RELATIVE_MEMBER_REQUIRED")
    rel = PurePosixPath(name)
    need(not rel.is_absolute() and all(p not in ("", ".", "..") for p in rel.parts), "UNSAFE_MEMBER")
    root = Path(root).resolve()
    path = root.joinpath(*rel.parts)
    need(all(not root.joinpath(*rel.parts[:i]).is_symlink() for i in range(1, len(rel.parts) + 1)),
         "SYMLINK_MEMBER")
    need(path.is_file() and path.stat().st_size <= limit and path.resolve().is_relative_to(root),
         "MISSING_OR_OVERSIZED_MEMBER")
    raw = path.read_bytes()
    if expected is not None:
        need(is_digest(expected) and digest(raw) == expected, "MEMBER_HASH_MISMATCH")
    return raw


def verify_lineage(rows):
    """Transitive audio/voice ancestry; engine family is deliberately not an edge."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(a, b):
        parent[find(a)] = find(b)

    ids = set()
    for row in rows:
        need(row.get("row_id") not in ids and isinstance(row.get("row_id"), str), "DUPLICATE_ROW")
        ids.add(row["row_id"])
        need(row.get("role") in ROLES and row.get("condition_id") in CONDITIONS, "ROW_ROLE_OR_CONDITION")
        need(isinstance(row.get("source_id"), str) and row["source_id"], "SOURCE_ROOT_REQUIRED")
        need(isinstance(row.get("engine_family"), str) and row["engine_family"], "ENGINE_FAMILY_REQUIRED")
        ancestors = row.get("ancestor_ids")
        need(isinstance(ancestors, list) and bool(ancestors)
             and all(isinstance(a, str) and a for a in ancestors), "AUDIO_ANCESTRY_REQUIRED")
        nodes = ["source:" + row["source_id"]] + ["audio:" + a for a in ancestors]
        if row.get("pcm_sha256"):
            need(is_digest(row["pcm_sha256"]), "PCM_HASH")
            nodes.append("pcm:" + row["pcm_sha256"])
        for node in nodes:
            union(nodes[0], node)
    roles = {}
    for row in rows:
        group = find("source:" + row["source_id"])
        roles.setdefault(group, set()).add(row["role"])
    need(all(len(items) == 1 for items in roles.values()), "CROSS_SPLIT_AUDIO_ANCESTRY")
    return {row["row_id"]: find("source:" + row["source_id"]) for row in rows}
