"""Strict metadata contracts for a future independently registered local run.

Validation is not authorization. This package has no training/source execution
entry point and does not relax any existing GitHub guard. Fixture identities
have a distinct purpose and can never become a research execution identity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re

KIND = "local-independent-v1"
PROVIDER = "chatgpt-library-version-cas-v1"
CANDIDATES = ("MERO", "VOSEN")
PURPOSES = ("research-metadata-only", "fixture-only")
CODE_FILES = (
    "research/english_kws_v7/local_execution/__init__.py",
    "research/english_kws_v7/local_execution/identity.py",
    "research/english_kws_v7/local_execution/claims.py",
    "research/english_kws_v7/local_execution/ledger.py",
    "research/english_kws_v7/local_execution/sandbox.py",
    "research/english_kws_v7/local_execution/fixture_worker.py",
    "training/english_kws_dual_track_v7_train.py",
    "training/english_kws_dual_track_v7_silver.py",
    "automation/english_kws_dual_track_v7_admit.py",
)
BUDGET = {
    "optimizer_updates": 192,
    "train_forwards": 384,
    "development_forwards_max": 24,
    "frozen_reload_forwards": 2,
    "onnx_trace_forwards_max": 1,
    "source_observer_or_encoder_calls": 0,
    "parity_or_g5_forwards": 0,
    "retries": 0,
}
POLICY = {
    "train_groups": 6,
    "development_groups": 2,
    "unknown_is_background": False,
    "train_only_normalization": True,
    "development_after_freeze": True,
    "shared_model_or_optimizer_state": False,
    "candidate_snapshot_readonly": True,
    "worker_network": False,
    "full_packet_available_to_worker": False,
    "other_candidate_available_to_worker": False,
    "protected_g5_available_to_worker": False,
    "parent_credentials_available_to_worker": False,
    "product_promotion_allowed": False,
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def exact(value, keys, reason):
    need(type(value) is dict and set(value) == set(keys), reason)
    return value


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def digest(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None and value != "0" * 64


def sha(raw):
    need(type(raw) is bytes, "RAW_BYTES_REQUIRED")
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def parse(raw):
    need(type(raw) is bytes and 0 < len(raw) <= 4 * 1024 * 1024, "BOUNDED_JSON_BYTES")
    return json.loads(raw, object_pairs_hook=_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def read(path):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
         "REGULAR_JSON_PATH")
    need(0 < path.stat().st_size <= 4 * 1024 * 1024, "BOUNDED_JSON_FILE")
    raw = path.read_bytes()
    return parse(raw), raw


def relative(value):
    need(type(value) is str and value and "\\" not in value and "\0" not in value,
         "SAFE_RELATIVE_PATH")
    path = PurePosixPath(value)
    need(not path.is_absolute() and path.as_posix() == value
         and all(p not in (".", "..", "") for p in path.parts), "SAFE_RELATIVE_PATH")
    return value


def study(value):
    need(type(value) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{7,119}", value), "STUDY_ID")
    return value


def registry_pin(value):
    exact(value, ("provider", "library_file_id", "genesis_sha256", "creation_response_sha256"),
          "EXACT_PREEXISTING_REGISTRY_PIN")
    need(value["provider"] == PROVIDER and type(value["library_file_id"]) is str
         and re.fullmatch(r"libfile[-_][A-Za-z0-9_-]{8,240}", value["library_file_id"])
         and digest(value["genesis_sha256"]) and digest(value["creation_response_sha256"]),
         "STABLE_REGISTRY_ID_AND_ACTUAL_CREATION_RECEIPT")
    return value


def snapshot_pin(value):
    exact(value, ("snapshot_sha256", "archive_sha256", "archive_bytes", "inventory_sha256", "custody_sha256"),
          "EXACT_CANDIDATE_SNAPSHOT_PIN")
    need(integer(value["archive_bytes"], 1) and value["archive_bytes"] <= 64 * 1024 * 1024
         and all(digest(value[k]) for k in value if k != "archive_bytes"), "SIZED_CANDIDATE_SNAPSHOT")
    return value


def validate_plan(value):
    exact(value, ("schema", "kind", "purpose", "study_id", "study_spec_sha256", "enabled", "status", "registration",
                  "pipeline", "runtime", "registry", "release", "budget", "policy", "training_authority"),
          "EXACT_LOCAL_PLAN")
    need(value["schema"] == "kws-v7-local-execution-plan-v1" and value["kind"] == KIND
         and value["purpose"] in PURPOSES and type(value["enabled"]) is bool
         and value["training_authority"] is False, "LOCAL_PLAN_NOT_TRAINING_AUTHORITY")
    study(value["study_id"])
    need(type(value["budget"]) is dict and canonical(value["budget"]) == canonical(BUDGET)
         and type(value["policy"]) is dict and canonical(value["policy"]) == canonical(POLICY),
         "UNCHANGED_SCIENTIFIC_AND_BUDGET_CONTRACT")
    bound = ("study_spec_sha256", "registration", "pipeline", "runtime", "registry", "release")
    if not value["enabled"]:
        need(value["status"] == "WAITING_FOR_G3_AND_PERSISTENT_CLAIM"
             and all(value[k] is None for k in bound), "EXACT_DISABLED_LOCAL_PLAN")
        return value
    need(value["status"] == "REGISTERED_METADATA_ONLY_NO_EXECUTION_ENTRY", "METADATA_VALIDATION_ONLY")
    need(digest(value["study_spec_sha256"]), "IMMUTABLE_STUDY_SPEC_BEFORE_REGISTRY_CREATION")
    registration = exact(value["registration"], ("ref", "sha256"), "PUBLIC_REGISTRATION_PIN")
    need(type(registration["ref"]) is str and re.fullmatch(r"[a-f0-9]{40}:research/[^\s]+", registration["ref"])
         and digest(registration["sha256"]), "FIXED_PUBLIC_REGISTRATION")
    relative(registration["ref"].partition(":")[2])
    pipeline = exact(value["pipeline"], ("commit", "code_pins"), "PIPELINE_COMMIT_AND_CODE")
    need(type(pipeline["commit"]) is str and re.fullmatch(r"[a-f0-9]{40}", pipeline["commit"])
         and type(pipeline["code_pins"]) is dict and set(pipeline["code_pins"]) == set(CODE_FILES)
         and all(digest(v) for v in pipeline["code_pins"].values()), "COMPLETE_CODE_PIN_ROSTER")
    runtime = exact(value["runtime"], ("python_sha256", "inventory_sha256", "export_trace_cap"), "EXACT_LOCAL_RUNTIME")
    need(digest(runtime["python_sha256"]) and digest(runtime["inventory_sha256"])
         and type(runtime["export_trace_cap"]) is int and runtime["export_trace_cap"] == 1,
         "EXACT_RUNTIME_AND_EXPORT_BUDGET")
    registry_pin(value["registry"])
    release = exact(value["release"], ("source_execution_sha256", "source_registration_sha256",
                    "packet_files_sha256", "confirmation_sha256", "snapshots"), "EXACT_REAL_G3_RELEASE")
    need(all(digest(release[k]) for k in release if k != "snapshots")
         and type(release["snapshots"]) is dict and bool(release["snapshots"])
         and set(release["snapshots"]) <= set(CANDIDATES), "NONEMPTY_ACTUALLY_ADMITTED_CANDIDATES")
    for pin in release["snapshots"].values():
        snapshot_pin(pin)
    need(len({p["snapshot_sha256"] for p in release["snapshots"].values()}) == len(release["snapshots"]),
         "DISTINCT_CANDIDATE_SNAPSHOT_IDENTITIES")
    return value


def validate_binding(value, plan_raw):
    plan = validate_plan(parse(plan_raw))
    exact(value, ("schema", "kind", "purpose", "enabled", "training_plan_file_sha256",
                  "training_plan_canonical_sha256", "registry", "snapshots", "private_retention_receipt_sha256"),
          "EXACT_LOCAL_BINDING")
    need(value["schema"] == "kws-v7-local-training-binding-v1" and value["kind"] == KIND
         and value["purpose"] == plan["purpose"] and type(value["enabled"]) is bool
         and value["enabled"] == plan["enabled"], "SAME_TYPED_LOCAL_BINDING")
    if not value["enabled"]:
        need(value["snapshots"] == {} and all(value[k] is None for k in (
             "training_plan_file_sha256", "training_plan_canonical_sha256", "registry", "private_retention_receipt_sha256")),
             "EXACT_DISABLED_LOCAL_BINDING")
        return value
    registry_pin(value["registry"])
    need(type(value["snapshots"]) is dict, "EXACT_SNAPSHOT_MAP")
    for pin in value["snapshots"].values():
        snapshot_pin(pin)
    need(value["training_plan_file_sha256"] == sha(plan_raw)
         and value["training_plan_canonical_sha256"] == sha(canonical(plan))
         and canonical(value["registry"]) == canonical(plan["registry"])
         and canonical(value["snapshots"]) == canonical(plan["release"]["snapshots"])
         and digest(value["private_retention_receipt_sha256"]), "EXACT_PLAN_SNAPSHOTS_AND_EXTERNAL_RETENTION")
    return value


def validate_identity(value, plan, candidate):
    validate_plan(plan)
    need(plan["enabled"] is True and candidate in plan["release"]["snapshots"], "CANDIDATE_NOT_RELEASED")
    exact(value, ("schema", "kind", "purpose", "study_id", "candidate", "execution_id", "attempt",
                  "plan_canonical_sha256", "registry_file_id", "claim_receipt_sha256", "started_sha256"),
          "EXACT_LOCAL_EXECUTION_IDENTITY_NO_GITHUB_FIELDS")
    need(value["schema"] == "kws-v7-local-execution-identity-v1" and value["kind"] == KIND
         and value["purpose"] == plan["purpose"] and value["study_id"] == plan["study_id"]
         and value["candidate"] == candidate and type(value["attempt"]) is int and value["attempt"] == 1
         and type(value["execution_id"]) is str and re.fullmatch(r"[a-f0-9]{32}", value["execution_id"])
         and value["plan_canonical_sha256"] == sha(canonical(plan))
         and value["registry_file_id"] == plan["registry"]["library_file_id"]
         and digest(value["claim_receipt_sha256"]) and digest(value["started_sha256"]),
         "ACTUAL_LOCAL_EXECUTION_BINDING")
    return value


def require_training_entry(*_args, **_kwargs):
    raise ValueError("FOUNDATIONS_ONLY_NO_TRAINING_OR_SOURCE_EXECUTION_ENTRY")
