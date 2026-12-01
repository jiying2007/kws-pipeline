"""Encode a frozen research working point for the V7 board startup API."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

RECORD = struct.Struct("<8sIQQ64s64s64s")
SAMPLE_LIMIT = (1 << 63) - 1
CANDIDATES = {"VOSEN": ("hey-vosen-v7", 1), "MERO": ("hey-mero-v7", 2)}


def hex_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256")
    return value.encode("ascii")


def encode(pack: bytes, manifest: dict, point: dict, frontend: str, firmware: str) -> bytes:
    candidate = manifest["candidate"]
    candidate_id, keyword_id = CANDIDATES[candidate]
    digest = hashlib.sha256(pack).hexdigest()
    if (manifest.get("schema") != "english-kws-dual-track-v7-model-manifest-v1"
            or manifest.get("candidate_id") != candidate_id
            or manifest.get("pack_bytes") != len(pack) or len(pack) != 216960
            or pack[:16] != struct.pack("<8sII", b"KWSV7C01", 1, 54236)
            or manifest.get("pack_sha256") != digest):
        raise ValueError("model manifest does not match candidate pack")
    if (point.get("schema") != "english-kws-v7-frozen-working-point-v1"
            or point.get("candidate_id") != candidate_id or point.get("pack_sha256") != digest):
        raise ValueError("working point does not match candidate pack")
    gap, cooldown = point["max_gap_samples"], point["cooldown_samples"]
    if (type(gap) is not int or not 0 < gap <= SAMPLE_LIMIT
            or type(cooldown) is not int or not 0 <= cooldown <= SAMPLE_LIMIT):
        raise ValueError("invalid decoder sample counts")
    return RECORD.pack(b"KWV7BND1", keyword_id, gap, cooldown, hex_digest(digest),
                       hex_digest(frontend), hex_digest(firmware))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "model-manifest", "working-point", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--frontend-sha256", required=True)
    parser.add_argument("--firmware-sha256", required=True)
    args = parser.parse_args()
    record = encode(args.pack.read_bytes(), json.loads(args.model_manifest.read_bytes()),
                    json.loads(args.working_point.read_bytes()), args.frontend_sha256,
                    args.firmware_sha256)
    with args.output.open("xb") as target:
        target.write(record)
    print(hashlib.sha256(record).hexdigest())


if __name__ == "__main__":
    main()
