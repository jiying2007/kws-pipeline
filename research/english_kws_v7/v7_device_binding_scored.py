"""Encode the separately versioned CTC-scored device binding."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

import v7_device_binding as legacy
import v7_ctc_scored as scored

RECORD = struct.Struct("<8sIIIQdd64s64s64s")
CANDIDATES = legacy.CANDIDATES
hex_digest = legacy.hex_digest

MODEL_SCHEMA = "kws-exploration-trained-model-v1"
PROVENANCE_FIELDS = ("training_protocol_sha256", "source_qualification_id", "snapshot_sha256",
                     "checkpoint_sha256", "candidate_manifest_sha256", "export_parity_sha256",
                     "training_release_sha256")


def nonzero_digest(value):
    hex_digest(value)
    if value == "0" * 64:
        raise ValueError("unbound zero provenance hash")


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema") != MODEL_SCHEMA:
        raise ValueError("scored replay requires the new qualified exploration model schema")
    candidate = manifest.get("candidate")
    if candidate not in CANDIDATES:
        raise ValueError("unknown exploration model candidate")
    candidate_id, keyword_id = CANDIDATES[candidate]
    if (manifest.get("candidate_id") != candidate_id or type(manifest.get("keyword_id")) is not int
            or manifest["keyword_id"] != keyword_id or type(manifest.get("pack_bytes")) is not int
            or manifest["pack_bytes"] != 216960 or manifest.get("export_parity_passed") is not True
            or manifest.get("promotion_allowed") is not False or manifest.get("synthetic_research_only") is not True):
        raise ValueError("unqualified exploration model identity or release scope")
    for field in (*PROVENANCE_FIELDS, "pack_sha256"):
        nonzero_digest(manifest.get(field))
    parity = manifest.get("export_parity")
    if (not isinstance(parity, dict) or parity.get("passed") is not True or parity.get("allclose") is not True
            or type(parity.get("compared_frames")) is not int or parity["compared_frames"] <= 0
            or type(parity.get("native_forwards")) is not int or parity["native_forwards"] <= 0):
        raise ValueError("actual numeric export parity evidence required")
    nonzero_digest(parity.get("runner_sha256"))
    for field in ("max_abs", "atol", "rtol"):
        value = parity.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid numeric export parity evidence")
    if parity["atol"] > .002 or parity["rtol"] > .002:
        raise ValueError("export parity tolerances exceed the registered numerical bound")
    sources = parity.get("source_sha256")
    if not isinstance(sources, dict) or set(sources) != {
            "v7_c11_dump_logits.c", "v7_ctc.c", "v7_kws_stream.c", "v7_device_binding.c", "sha256.c"}:
        raise ValueError("export parity native source identity is incomplete")
    for value in sources.values():
        nonzero_digest(value)
    report_bytes = json.dumps(parity, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                              allow_nan=False).encode("utf-8") + b"\n"
    if hashlib.sha256(report_bytes).hexdigest() != manifest["export_parity_sha256"]:
        raise ValueError("export parity original report identity changed")
    return candidate


def encode(pack, manifest, point, frontend, firmware):
    candidate = validate_manifest(manifest)
    candidate_id, keyword_id = CANDIDATES[candidate]
    digest = hashlib.sha256(pack).hexdigest()
    if (len(pack) != manifest["pack_bytes"] or manifest["pack_sha256"] != digest
            or pack[:16] != struct.pack("<8sII", b"KWSV7C01", 1, 54236)):
        raise ValueError("exploration model manifest does not match the actual pack")
    if (point.get("schema") != scored.POINT_SCHEMA or point.get("candidate_id") != candidate_id
            or point.get("pack_sha256") != digest):
        raise ValueError("scored working point does not bind this candidate pack")
    p = scored.parameters_from_working_point(point)
    if set(point) != set(scored.FIELDS) | {"schema", "candidate_id", "pack_sha256"}:
        raise ValueError("unexpected scored working-point fields")
    return RECORD.pack(b"KWV7S001", keyword_id, p["min_window_frames"], p["max_window_frames"],
                       p["cooldown_samples"], p["score_threshold"], p["min_complete_margin"],
                       hex_digest(digest), hex_digest(frontend), hex_digest(firmware))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "model-manifest", "working-point", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--frontend-sha256", required=True)
    parser.add_argument("--firmware-sha256", required=True)
    args = parser.parse_args()
    data = encode(args.pack.read_bytes(), json.loads(args.model_manifest.read_bytes()),
                  json.loads(args.working_point.read_bytes()), args.frontend_sha256, args.firmware_sha256)
    with args.output.open("xb") as stream:
        stream.write(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
