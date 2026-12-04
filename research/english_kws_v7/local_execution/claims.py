"""Pure contracts for one pre-created, externally held version-CAS registry.

No function here creates a provider object, sends a write, grants execution, or
authenticates arbitrary JSON as a provider response. A trusted coordinator must
obtain actual service responses, retain them, and supply their independent pins.
The worker never receives that coordinator's credentials.

The stable registry ID is preregistered once for the whole study. The claim key
omits local directories. A conflict is terminal for that attempted claim, never
an instruction to create a second registry or choose a new execution ID.
"""
from __future__ import annotations

import re

from .identity import (CANDIDATES, KIND, PURPOSES, canonical, digest, exact,
                       integer, need, parse, sha, study, validate_plan)

BASE_SLOT_KEYS = ("state", "candidate", "claim_key", "execution_id", "attempt", "plan_file_sha256")
TERMINAL_STATES = ("COMPLETED", "STOPPED", "UNKNOWN")


def execution_id(value):
    need(type(value) is str and re.fullmatch(r"[a-f0-9]{32}", value), "EXECUTION_ID_32_HEX")
    return value


def claim_key(study_id, study_spec_sha256, candidate):
    study(study_id)
    need(digest(study_spec_sha256) and candidate in CANDIDATES, "CLAIM_STUDY_SPEC_AND_CANDIDATE")
    return sha(canonical([study_id, study_spec_sha256, candidate]))


def genesis(study_id, study_spec_sha256, purpose):
    """Return bytes to preregister, without creating any persistent object."""
    study(study_id)
    need(digest(study_spec_sha256) and purpose in PURPOSES, "GENESIS_SCOPE")
    return canonical({"schema": "kws-v7-local-claim-registry-v1", "kind": KIND,
                      "purpose": purpose, "study_id": study_id,
                      "study_spec_sha256": study_spec_sha256,
                      "slots": dict.fromkeys(CANDIDATES)}) + b"\n"


def validate_registry(value):
    exact(value, ("schema", "kind", "purpose", "study_id", "study_spec_sha256", "slots"),
          "EXACT_PERSISTENT_REGISTRY")
    need(value["schema"] == "kws-v7-local-claim-registry-v1" and value["kind"] == KIND
         and value["purpose"] in PURPOSES and digest(value["study_spec_sha256"]), "REGISTRY_KIND_SCOPE")
    study(value["study_id"])
    exact(value["slots"], CANDIDATES, "EXACT_TWO_FIXED_CANDIDATE_SLOTS")
    for candidate, slot in value["slots"].items():
        if slot is None:
            continue
        need(type(slot) is dict and slot.get("state") in ("CLAIMED", *TERMINAL_STATES), "CLAIM_STATE")
        keys = BASE_SLOT_KEYS if slot["state"] == "CLAIMED" else (*BASE_SLOT_KEYS, "terminal_receipt_sha256")
        exact(slot, keys, "EXACT_CLAIM_SLOT")
        execution_id(slot["execution_id"])
        need(slot["candidate"] == candidate and type(slot["attempt"]) is int and slot["attempt"] == 1
             and digest(slot["plan_file_sha256"])
             and slot["claim_key"] == claim_key(value["study_id"], value["study_spec_sha256"], candidate),
             "DIRECTORY_INDEPENDENT_FIRST_CLAIM")
        if slot["state"] != "CLAIMED":
            need(digest(slot["terminal_receipt_sha256"]), "TERMINAL_EVIDENCE_PIN")
    return value


def _actual_readback(value, stable_id):
    exact(value, ("status", "selected_library_file_id", "library_file_id", "file_id", "current_version_number",
                  "workspace_path", "size_bytes", "local_metadata_applied", "preview"), "EXACT_REAL_READBACK")
    need(value["status"] == "succeeded" and value["local_metadata_applied"] is True
         and value["selected_library_file_id"] == value["library_file_id"] == stable_id
         and integer(value["current_version_number"]) and integer(value["size_bytes"], 1)
         and type(value["file_id"]) is str and re.fullmatch(r"file[-_][A-Za-z0-9_-]{8,240}", value["file_id"]),
         "ACTUAL_READBACK_IDENTITY_VERSION_AND_SIZE")
    preview = exact(value["preview"], ("encoding", "byte_limit", "truncated", "complete", "text"),
                    "FULL_SMALL_REGISTRY_READBACK_PREVIEW")
    need(preview["encoding"] == "utf-8" and preview["complete"] is True and preview["truncated"] is False
         and integer(preview["byte_limit"], 1) and type(preview["text"]) is str,
         "NO_PARTIAL_OR_UNCERTAIN_REGISTRY_READ")
    raw = preview["text"].encode("utf-8")
    need(len(raw) == value["size_bytes"] and len(raw) <= preview["byte_limit"], "COMPLETE_ACTUAL_REGISTRY_BYTES")
    return raw


def _writer_success(value, purpose, stable_id):
    exact(value, ("local_path", "purpose", "status", "file_id", "library_file_id", "file_name",
                  "local_metadata_applied", "path", "current_version_number"), "EXACT_REAL_WRITER_SUCCESS")
    need(value["status"] == "succeeded" and value["purpose"] == purpose and value["library_file_id"] == stable_id
         and value["local_metadata_applied"] is True and integer(value["current_version_number"])
         and type(value["file_id"]) is str and re.fullmatch(r"file[-_][A-Za-z0-9_-]{8,240}", value["file_id"])
         and all(type(value[k]) is str and bool(value[k]) for k in ("local_path", "path", "file_name")),
         "TYPED_ACTUAL_PROVIDER_SUCCESS")


def _context(plan_raw, before_raw, before_receipt_raw, candidate, trusted_readback_sha256):
    plan = validate_plan(parse(plan_raw))
    need(plan["enabled"] is True and candidate in plan["release"]["snapshots"], "ADMITTED_CANDIDATE_ONLY")
    receipt = parse(before_receipt_raw)
    if type(receipt) is dict and set(receipt) == {"results"}:
        # A true pinned creation receipt can only authorize expected version 0.
        # If the provider has already advanced, its CAS must reject this request.
        need(sha(before_receipt_raw) == plan["registry"]["creation_response_sha256"],
             "PREREGISTERED_ACTUAL_GENESIS_CREATION_RECEIPT")
        need(type(receipt["results"]) is list and len(receipt["results"]) == 1, "ONE_ACTUAL_CREATION_RESULT")
        value = receipt["results"][0]
        _writer_success(value, "create_library_file", plan["registry"]["library_file_id"])
        need(value["current_version_number"] == 0, "ACTUAL_CREATION_IS_VERSION_ZERO")
        before_version, origin = 0, "creation"
    else:
        # This pin must be retained by the authenticated external coordinator.
        # It is deliberately not read from the claimant's request or registry.
        receipt = _pinned(before_receipt_raw, trusted_readback_sha256)
        actual = _actual_readback(receipt, plan["registry"]["library_file_id"])
        need(actual == before_raw, "CLAIM_BEFORE_BYTES_MATCH_ACTUAL_SERVICE_READ")
        before_version, origin = receipt["current_version_number"], "readback"
    if before_version == 0:
        need(sha(before_raw) == plan["registry"]["genesis_sha256"], "VERSION_ZERO_EXACT_PREREGISTERED_GENESIS")
    before = validate_registry(parse(before_raw))
    if before_version == 0:
        need(all(slot is None for slot in before["slots"].values()), "GENESIS_HAS_NO_CLAIMS")
    for key in ("study_id", "study_spec_sha256", "purpose", "kind"):
        need(before[key] == plan[key], "SAME_PREREGISTERED_REGISTRY_SCOPE")
    return plan, before, before_version, {"kind": origin, "sha256": sha(before_receipt_raw)}


def _request(plan, before_raw, before_version, before_receipt, after, candidate, operation):
    after_raw = canonical(validate_registry(after)) + b"\n"
    return {"schema": "kws-v7-local-registry-cas-request-v1", "kind": KIND,
            "purpose": plan["purpose"], "operation": operation, "candidate": candidate,
            "library_file_id": plan["registry"]["library_file_id"],
            "expected_current_version": before_version,
            "before_receipt": before_receipt,
            "before_sha256": sha(before_raw), "after_sha256": sha(after_raw),
            "after_bytes": len(after_raw)}, after_raw


def prepare_claim(plan_raw, before_raw, before_receipt_raw, candidate, new_execution_id, *,
                  trusted_readback_sha256=None):
    """Prepare exactly one replace against the stable ID and actual read version."""
    plan, before, version, receipt = _context(plan_raw, before_raw, before_receipt_raw, candidate,
                                             trusted_readback_sha256)
    execution_id(new_execution_id)
    need(before["slots"][candidate] is None, "CANDIDATE_ALREADY_CLAIMED_NO_REUSE")
    after = parse(canonical(before))
    after["slots"][candidate] = {
        "state": "CLAIMED", "candidate": candidate,
        "claim_key": claim_key(plan["study_id"], plan["study_spec_sha256"], candidate),
        "execution_id": new_execution_id, "attempt": 1, "plan_file_sha256": sha(plan_raw),
    }
    return _request(plan, before_raw, version, receipt, after, candidate, "claim")


def prepare_terminal(plan_raw, before_raw, before_receipt_raw, candidate, current_execution_id,
                     state, terminal_receipt_sha256, *, trusted_readback_sha256):
    """Finish a claim without freeing it. Failure to persist leaves it CLAIMED."""
    plan, before, version, receipt = _context(plan_raw, before_raw, before_receipt_raw, candidate,
                                             trusted_readback_sha256)
    execution_id(current_execution_id)
    slot = before["slots"][candidate]
    need(slot is not None and slot["state"] == "CLAIMED"
         and slot["execution_id"] == current_execution_id
         and slot["plan_file_sha256"] == sha(plan_raw), "SAME_FIRST_CLAIM_REQUIRED")
    need(state in TERMINAL_STATES and digest(terminal_receipt_sha256), "TERMINAL_STATE_AND_PIN")
    after = parse(canonical(before))
    after["slots"][candidate].update(state=state, terminal_receipt_sha256=terminal_receipt_sha256)
    return _request(plan, before_raw, version, receipt, after, candidate, "terminal")


def validate_transition(request, before_raw, after_raw):
    """Check a proposed mutation; all other study/candidate bytes remain fixed."""
    exact(request, ("schema", "kind", "purpose", "operation", "candidate", "library_file_id",
                    "expected_current_version", "before_receipt", "before_sha256", "after_sha256", "after_bytes"),
          "EXACT_CAS_REQUEST")
    need(request["schema"] == "kws-v7-local-registry-cas-request-v1" and request["kind"] == KIND
         and request["purpose"] in PURPOSES and request["operation"] in ("claim", "terminal")
         and integer(request["expected_current_version"])
         and integer(request["after_bytes"], 1) and request["after_bytes"] == len(after_raw)
         and request["before_sha256"] == sha(before_raw)
         and request["after_sha256"] == sha(after_raw), "EXACT_CAS_PAYLOAD")
    exact(request["before_receipt"], ("kind", "sha256"), "EXTERNAL_PRECONDITION_RECEIPT")
    need(request["before_receipt"]["kind"] in ("creation", "readback")
         and digest(request["before_receipt"]["sha256"]), "ACTUAL_PRECONDITION_PIN")
    need(type(request["library_file_id"]) is str
         and re.fullmatch(r"libfile[-_][A-Za-z0-9_-]{8,240}", request["library_file_id"]),
         "STABLE_PROVIDER_ID_NOT_OUTPUT_DIRECTORY")
    before, after = (validate_registry(parse(raw)) for raw in (before_raw, after_raw))
    candidate = request["candidate"]
    need(candidate in CANDIDATES and request["purpose"] == before["purpose"], "CLAIM_PURPOSE")
    need(canonical({k: v for k, v in before.items() if k != "slots"})
         == canonical({k: v for k, v in after.items() if k != "slots"}), "IMMUTABLE_STUDY_SCOPE")
    other = next(c for c in CANDIDATES if c != candidate)
    need(canonical(before["slots"][other]) == canonical(after["slots"][other]), "OTHER_CANDIDATE_UNCHANGED")
    first, last = before["slots"][candidate], after["slots"][candidate]
    if request["operation"] == "claim":
        need(first is None and last is not None and last["state"] == "CLAIMED", "ONLY_UNCLAIMED_TO_CLAIMED")
    else:
        need(first is not None and first["state"] == "CLAIMED" and last is not None
             and last["state"] in TERMINAL_STATES, "NO_TERMINAL_RESET_OR_REUSE")
        need(canonical({k: v for k, v in first.items() if k != "state"})
             == canonical({k: v for k, v in last.items() if k not in ("state", "terminal_receipt_sha256")}),
             "FIRST_CLAIM_IDENTITY_PERMANENT")
    return after


def _pinned(raw, expected_sha256):
    need(digest(expected_sha256) and sha(raw) == expected_sha256, "TRUSTED_EXTERNAL_RESPONSE_PIN")
    return parse(raw)


def accept_provider_closure(plan_raw, request, before_raw, before_receipt_raw, after_raw, provider_response_raw,
                            readback_response_raw, final_raw, *, expected_provider_response_sha256,
                            expected_readback_response_sha256, trusted_before_readback_sha256=None):
    """Validate actual externally pinned writer/readback results, never grant a run.

    The expected hashes must come from the authenticated coordinator's retained
    responses, not from the same untrusted claimant. Hashes are bindings, not
    provider signatures. A concurrent later version fails this exact closure;
    it does not authorize another mutation, claim, or execution attempt.
    """
    after = validate_transition(request, before_raw, after_raw)
    plan, before, version, before_receipt = _context(plan_raw, before_raw, before_receipt_raw,
        request["candidate"], trusted_before_readback_sha256)
    need(request["expected_current_version"] == version and request["before_receipt"] == before_receipt
         and request["library_file_id"] == plan["registry"]["library_file_id"]
         and after["slots"][request["candidate"]]["plan_file_sha256"] == sha(plan_raw),
         "EXACT_AUTHENTICATED_PRECONDITION_AND_PLAN")
    response = _pinned(provider_response_raw, expected_provider_response_sha256)
    exact(response, ("results",), "ONE_PROVIDER_WRITE_RESULT")
    need(type(response["results"]) is list and len(response["results"]) == 1, "ONE_PROVIDER_WRITE_RESULT")
    result = response["results"][0]
    need(type(result) is dict and result.get("status") == "succeeded", "PROVIDER_DID_NOT_ACCEPT_CAS_STOP")
    _writer_success(result, "replace_library_file", request["library_file_id"])
    need(result["purpose"] == "replace_library_file"
         and result["library_file_id"] == request["library_file_id"]
         and type(result["current_version_number"]) is int
         and result["current_version_number"] == request["expected_current_version"] + 1
         and result["local_metadata_applied"] is True
         and type(result["file_id"]) is str and re.fullmatch(r"file[-_][A-Za-z0-9_-]{8,240}", result["file_id"]),
         "ACTUAL_NEXT_VERSION_SAME_REGISTRY")
    readback = _pinned(readback_response_raw, expected_readback_response_sha256)
    actual_final = _actual_readback(readback, request["library_file_id"])
    need(readback["status"] == "succeeded" and readback["local_metadata_applied"] is True
         and readback["selected_library_file_id"] == readback["library_file_id"] == request["library_file_id"]
         and readback["file_id"] == result["file_id"]
         and type(readback["current_version_number"]) is int
         and readback["current_version_number"] == result["current_version_number"]
         and integer(readback["size_bytes"], 1) and readback["size_bytes"] == len(final_raw)
         and actual_final == final_raw == after_raw, "ACTUAL_EXACT_VERSION_AND_BYTES_READBACK")
    return {"schema": "kws-v7-local-registry-closure-v1", "kind": KIND, "purpose": request["purpose"],
            "operation": request["operation"], "library_file_id": request["library_file_id"],
            "version": result["current_version_number"], "registry_sha256": sha(final_raw),
            "request_sha256": sha(canonical(request)),
            "provider_response_sha256": expected_provider_response_sha256,
            "readback_response_sha256": expected_readback_response_sha256,
            "claim": after["slots"][request["candidate"]], "training_authority": False}
