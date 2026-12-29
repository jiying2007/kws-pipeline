#!/usr/bin/env python3
"""Offline research index and private byte verification; never authorizes training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile

SCHEMA = "english-kws-research-index-v1"
PRIVATE_SCHEMA = "kws-private-archive-inventory-v1"
POLICY = {
    "training": "SYNTHETIC_ONLY",
    "target_admission": "NOT_ESTABLISHED",
    "product_acceptance": "DEFERRED_NOT_RUN",
    "device_acceptance": "NOT_RUN",
    "historical_scope": "EXPOSED_DEVELOPMENT",
    "public_projection": "AGGREGATE_ONLY",
}
SCOPES = {"EXPOSED_DEVELOPMENT", "HOST_ENGINEERING", "ARCHIVE_METADATA"}
DECISIONS = {"INVENTORY_ONLY", "UNREVIEWED", "REJECTED", "DIAGNOSTIC",
             "RESEARCH_ONLY", "RESEARCH_BASELINE"}
RECORD_FIELDS = {"id", "versions", "title", "scope", "decision", "observations", "next_step"}
INDEX_FIELDS = {"schema", "snapshot_date", "repository_base", "version_span",
                "policy", "historical_links", "records"}
PUBLIC_LINK = re.compile(r"https://github\.com/jiying2007/(?:kws-pipeline|kws-data)/pull/[1-9][0-9]*")
PRIVATE_MARKER = re.compile(r"libfile[_-]|file_[0-9a-f]{20,}|(?:https?://|sandbox:)|"
                            r"(?:[A-Za-z]:[\\/]|/workspace/|/home/|/tmp/)|"
                            r"<(?:blk|blank)>|[\w.-]+\.(?:wav|pcm|npz|pt|pth|safetensors|zip)\b",
                            re.IGNORECASE)


def fail_if(condition: bool, message: str) -> None:
    if condition:
        raise ValueError(message)


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        fail_if(key in result, "duplicate JSON key")
        result[key] = value
    return result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs,
                      parse_constant=lambda token: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def public_text(value, field):
    fail_if(not isinstance(value, str) or not value.strip() or len(value) > 3000,
            f"missing or invalid public {field}")
    fail_if(PRIVATE_MARKER.search(value) is not None, f"private marker in public {field}")


def validate_index(obj: dict) -> dict:
    fail_if(type(obj) is not dict or set(obj) != INDEX_FIELDS, "unexpected index fields")
    fail_if(obj["schema"] != SCHEMA, "unsupported schema")
    fail_if(obj["policy"] != POLICY, "evidence boundary changed")
    fail_if(not isinstance(obj["snapshot_date"], str) or
            re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", obj["snapshot_date"]) is None, "bad date")
    fail_if(not isinstance(obj["repository_base"], str) or
            re.fullmatch(r"[0-9a-f]{40}", obj["repository_base"]) is None, "bad base commit")
    span = obj["version_span"]
    fail_if(type(span) is not list or len(span) != 2 or any(type(v) is not int for v in span)
            or not 1 <= span[0] <= span[1] <= 9999, "bad version span")
    links = obj["historical_links"]
    fail_if(type(links) is not list or not links or any(not isinstance(x, str)
             or PUBLIC_LINK.fullmatch(x) is None for x in links), "nonpublic source locator")
    fail_if(len(set(links)) != len(links), "duplicate source link")
    records = obj["records"]
    fail_if(type(records) is not list or not records, "empty evidence index")
    covered, ids, counts = [], set(), {}
    for record in records:
        fail_if(type(record) is not dict or set(record) != RECORD_FIELDS, "unexpected record fields")
        versions = record["versions"]
        fail_if(type(versions) is not list or not versions or any(type(v) is not int for v in versions),
                "invalid version list")
        fail_if(not span[0] <= versions[0] <= versions[-1] <= span[1] or
                versions != list(range(versions[0], versions[-1]+1)), "noncontinuous version group")
        expected = f"V{versions[0]:03d}" + (f"-V{versions[-1]:03d}" if len(versions) > 1 else "")
        fail_if(record["id"] != expected or expected in ids, "duplicate or noncanonical id")
        ids.add(expected); covered.extend(versions)
        scope, decision = record["scope"], record["decision"]
        fail_if(not isinstance(scope, str) or scope not in SCOPES or
                not isinstance(decision, str) or decision not in DECISIONS, "invalid status")
        fail_if((scope == "ARCHIVE_METADATA") != (decision in {"INVENTORY_ONLY", "UNREVIEWED"}),
                "metadata cannot establish scientific or runtime outcomes")
        for field in ("title", "next_step"):
            public_text(record[field], field)
        obs = record["observations"]
        fail_if(type(obs) is not list or not obs, "missing observations")
        for item in obs:
            public_text(item, "observation")
        counts[decision] = counts.get(decision, 0) + 1
    fail_if(covered != list(range(span[0], span[1]+1)), "gap, duplicate, or reordered version")
    return {"records": len(records), "versions": len(covered), "decisions": counts,
            "scope": "aggregate index structure only; no admission or qualification"}


def prefix_digest(records):
    payload=json.dumps(records,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_history(index, pins):
    """Bind the append-only public record prefix to explicit Git milestones."""
    validate_index(index)
    fail_if(type(pins) is not dict or set(pins)!={"schema","milestones"} or
            pins["schema"]!="kws-public-research-history-v1", "invalid history pin format")
    ms=pins["milestones"]
    fail_if(type(ms) is not list or not ms, "missing history prefix pins")
    last=0
    for m in ms:
        fail_if(type(m) is not dict or set(m)!={"source_commit","record_count","version_span","prefix_sha256"},
                "invalid milestone fields")
        n=m["record_count"];span=m["version_span"];commit=m["source_commit"];sha=m["prefix_sha256"]
        fail_if(type(n) is not int or not last<n<=len(index["records"]), "history record count changed")
        fail_if(type(span) is not list or len(span)!=2 or
                span[0]!=index["version_span"][0] or span[1]!=index["records"][n-1]["versions"][-1],
                "historical span changed")
        fail_if(not isinstance(commit,str) or re.fullmatch(r"[0-9a-f]{40}",commit) is None or
                not isinstance(sha,str) or re.fullmatch(r"[0-9a-f]{64}",sha) is None,
                "invalid history identity")
        fail_if(prefix_digest(index["records"][:n])!=sha, "historical record bytes/meaning changed")
        last=n
    return {"milestones":len(ms),"pinned_records":last}


def verify_append(previous, current):
    """Historical corrections require a new sourced record, never an in-place rewrite."""
    validate_index(previous);validate_index(current)
    old=previous["records"];new=current["records"]
    fail_if(current["version_span"][0]!=previous["version_span"][0] or
            current["version_span"][1]<previous["version_span"][1] or len(new)<len(old),
            "historical coverage reduced")
    fail_if(new[:len(old)]!=old, "historical record changed; append a sourced superseding result")
    fail_if(current["historical_links"][:len(previous["historical_links"])]!=previous["historical_links"],
            "historical public source links changed")
    return {"previous_records":len(old),"new_records":len(new),"appended_records":len(new)-len(old)}


def verify_archive(manifest: dict, key: str, path: Path, *, crc: bool = False) -> dict:
    """Verify a selected explicit private file. Never downloads or extracts members."""
    fail_if(type(manifest) is not dict or manifest.get("schema") != PRIVATE_SCHEMA,
            "unsupported private inventory")
    items = manifest.get("archives")
    fail_if(type(items) is not list, "invalid private inventory")
    records = [r for r in items if isinstance(r, dict) and r.get("key") == key]
    fail_if(len(records) != 1, "missing or ambiguous archive key")
    record = records[0]
    digest = record.get("sha256")
    fail_if(not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None,
            "no verified digest; inventory metadata is not byte evidence")
    fail_if(type(record.get("bytes")) is not int or record["bytes"] < 0, "bad size")
    fail_if(path.is_symlink() or not path.is_file(), "not a regular local file")
    fail_if(path.stat().st_size != record["bytes"], "archive byte count mismatch")
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    actual = hasher.hexdigest()
    fail_if(actual != digest, "archive hash mismatch")
    count = None
    if crc:
        with zipfile.ZipFile(path) as archive:
            seen = set()
            for entry in archive.infolist():
                name = entry.filename
                rel = PurePosixPath(name)
                fail_if(not name or "\\" in name or rel.is_absolute() or
                        ".." in rel.parts or re.match(r"^[A-Za-z]:", name) is not None,
                        "unsafe ZIP member")
                fail_if(name in seen or stat.S_ISLNK(entry.external_attr >> 16),
                        "duplicate or symlink ZIP member")
                seen.add(name)
            fail_if(archive.testzip() is not None, "ZIP CRC mismatch")
            count = len(seen)
    return {"key": key, "bytes": record["bytes"], "sha256": actual,
            "crc_members": count, "scope": "selected local bytes only; no model execution"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("index")
    check.add_argument("--index", type=Path, default=Path(__file__).with_name("index.json"))
    check.add_argument("--history", type=Path, default=Path(__file__).with_name("history-pins.json"))
    check = sub.add_parser("append")
    check.add_argument("--previous", type=Path, required=True)
    check.add_argument("--index", type=Path, default=Path(__file__).with_name("index.json"))
    check = sub.add_parser("archive")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--key", required=True)
    check.add_argument("--file", type=Path, required=True)
    check.add_argument("--crc", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            index=read_json(args.index)
            result = validate_index(index)
            result.update(validate_history(index,read_json(args.history)))
        elif args.command == "append":
            result=verify_append(read_json(args.previous),read_json(args.index))
        else:
            result = verify_archive(read_json(args.manifest), args.key, args.file, crc=args.crc)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
