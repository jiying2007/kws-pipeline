"""Conditional W4 reservations in the existing shared exploration ledger.

Import and validate_baseline are read-only and construct no models. Only an
explicit reserve_fit call mutates a ledger. Tests must use temporary ledgers;
this component itself does not freeze a protocol or authorize a real fit.
Successful reservations remain consumed after failure; no refund/delete API.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

ARM = "W4-frame-ctc-lr10-native-request-v1"
SEEDS = {"MERO": 76001, "VOSEN": 76002}
BASELINE_SCHEMA = "kws-learning-rate-existing-budget-baseline-v1"
RESERVATION_SCHEMA = "kws-learning-rate-fit-reservation-v1"
PRIOR_SEEDS = {
    "W1R-short-input-native-pcm-v2": {"MERO": 75001, "VOSEN": 75002},
    "W2-native-request-phoneme-ctc-v1": {"MERO": 76001, "VOSEN": 76002},
    "W3-target-normalized-native-request-ctc-v1": {"MERO": 76001, "VOSEN": 76002},
}
PRIOR_CANONICAL_SCHEMAS = {
    "W2-native-request-phoneme-ctc-v1": "kws-weak-phone-fit-reservation-v1",
    "W3-target-normalized-native-request-ctc-v1": "kws-request-normalized-fit-reservation-v1",
}
RECORD_KEYS = {
    "schema", "arm", "candidate", "seed", "seed_index", "training_protocol_sha256",
    "corpus_sha256", "updates_reserved", "output", "global_budget_audit_sha256",
    "budget_baseline_sha256", "previous_global_fits", "previous_global_reserved_updates",
    "automatic_retries", "failure_releases_reservation",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def pinned(item):
    need(isinstance(item, dict) and set(item) == {"path", "sha256", "bytes"}, "EXACT_PIN")
    need(type(item["bytes"]) is int and item["bytes"] >= 0 and is_sha(item["sha256"]), "EXACT_PIN_SIZE_AND_SHA")
    path = Path(item["path"])
    need(path.is_absolute() and path.is_file() and not path.is_symlink(), "REGULAR_ABSOLUTE_PIN")
    raw = path.read_bytes()
    need(len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"], "PIN_CHANGED")
    return json.loads(raw)


def validate_baseline(protocol):
    """Read-only preflight; reserve_fit repeats every pin check under its lock."""
    ledger = Path(protocol["global_ledger"])
    need(ledger.is_absolute() and ledger.is_dir() and not ledger.is_symlink(), "EXISTING_SHARED_LEDGER_REQUIRED")
    audit = pinned(protocol["global_budget_audit"])
    need(audit["schema"] == "kws-dualwakeword-global-budget-audit-v1"
         and audit["ledger_absolute_path"] == str(ledger)
         and audit["global_max_fits"] == 16 and audit["global_max_updates"] == 32768,
         "ORIGINAL_GLOBAL_BUDGET")
    for name in ("historical_target_fits", "historical_target_updates"):
        need(type(audit[name]) is int and audit[name] >= 0, "NONNEGATIVE_HISTORICAL_BUDGET")
    baseline = pinned(protocol["budget_baseline"])
    need(baseline["schema"] == BASELINE_SCHEMA and baseline["global_ledger"] == str(ledger)
         and baseline["global_budget_audit"] == protocol["global_budget_audit"], "BOUND_W4_EXISTING_BASELINE")
    prior, pairs = {}, set()
    need(len(baseline["prior_fit_records"]) == 6, "EXACT_SIX_PRIOR_FIT_PINS")
    for item in baseline["prior_fit_records"]:
        path = Path(item["path"])
        need(path.parent == ledger and re.fullmatch(r"fit-[0-9a-f]{64}\.json", path.name)
             and path.name not in prior, "DISTINCT_ORIGINAL_FIT_PATH")
        value = pinned(item)
        arm, candidate = value.get("arm"), value.get("candidate")
        need(arm in PRIOR_SEEDS and candidate in SEEDS and (arm, candidate) not in pairs
             and value.get("seed") == PRIOR_SEEDS[arm][candidate]
             and type(value.get("updates_reserved")) is int and value["updates_reserved"] == 2048
             and value.get("seed_index") == 0
             and value.get("global_budget_audit_sha256") == protocol["global_budget_audit"]["sha256"]
             and is_sha(value.get("training_protocol_sha256")) and is_sha(value.get("corpus_sha256")),
             "EXACT_W1R_W2_W3_PRIOR_CANDIDATE_PAIRS")
        if arm in PRIOR_CANONICAL_SCHEMAS:
            prior_name = "W2" if arm == "W2-native-request-phoneme-ctc-v1" else "W3"
            need(set(value) == RECORD_KEYS and value.get("schema") == PRIOR_CANONICAL_SCHEMAS[arm]
                 and type(value.get("seed_index")) is int
                 and type(value.get("automatic_retries")) is int and value["automatic_retries"] == 0
                 and value.get("failure_releases_reservation") is False
                 and is_sha(value.get("budget_baseline_sha256"))
                 and type(value.get("previous_global_fits")) is int and value["previous_global_fits"] >= 0
                 and type(value.get("previous_global_reserved_updates")) is int
                 and value["previous_global_reserved_updates"] >= 0
                 and isinstance(value.get("output"), str) and Path(value["output"]).is_absolute(),
                 "ORIGINAL_" + prior_name + "_EXACT_RESERVATION_SCHEMA")
            raw = canonical(value)
            need(hashlib.sha256(raw).hexdigest() == item["sha256"]
                 and path.name == "fit-" + item["sha256"] + ".json",
                 "ORIGINAL_" + prior_name + "_CANONICAL_RESERVATION")
        # W1R uses its original historical filename scheme; its actual bytes
        # are pinned above and are never renamed to W2/W3/W4 content identities.
        prior[path.name] = value
        pairs.add((arm, candidate))
    need(pairs == {(arm, candidate) for arm in PRIOR_SEEDS for candidate in SEEDS}
         and len(prior) == baseline["prior_fits"] == 6
         and sum(r["updates_reserved"] for r in prior.values()) == baseline["prior_reserved_updates"] == 12288,
         "SIX_PRIOR_FITS_AND_12288_UPDATES_MUST_REMAIN")
    for arm, offset in (("W2-native-request-phoneme-ctc-v1", 2),
                        ("W3-target-normalized-native-request-ctc-v1", 4)):
        records = [value for value in prior.values() if value["arm"] == arm]
        expected_previous = {
            (audit["historical_target_fits"] + offset + index,
             audit["historical_target_updates"] + 2048 * (offset + index))
            for index in range(2)
        }
        need({(value["previous_global_fits"], value["previous_global_reserved_updates"])
              for value in records} == expected_previous, "PRIOR_ARM_RESERVATION_SEQUENCE_CHANGED")
        need(all(len({value[name] for value in records}) == 1
                 for name in ("training_protocol_sha256", "corpus_sha256", "budget_baseline_sha256"))
             and len({value["output"] for value in records}) == 2, "PRIOR_ARM_IDENTITY_CHANGED")
    preserved = baseline.get("preserved_non_fit_records", [])
    need(len(preserved) == 2
         and {Path(item["path"]).name for item in preserved} == {"holdout-MERO.json", "holdout-VOSEN.json"},
         "BOTH_OLD_HOLDOUT_CLAIMS_MUST_REMAIN")
    for item in preserved:
        path = Path(item["path"])
        need(path.parent == ledger, "ORIGINAL_LEDGER_CLAIM_PATH")
        value = pinned(item)
        candidate = path.stem.removeprefix("holdout-")
        need(value.get("schema") == "kws-weak-holdout-once-v2"
             and value.get("arm") == "W1R-short-input-native-pcm-v2"
             and value.get("candidate") == candidate and value.get("retry_allowed") is False,
             "ORIGINAL_HOLDOUT_ONCE_CLAIMS_NO_PAYLOAD_ACCESS")
    return ledger, audit, prior


def reserve_fit(protocol, protocol_sha, corpus_sha, candidate, output):
    """One W4 candidate once; return (record, absolute record path, file SHA)."""
    need(protocol.get("arm") == ARM and candidate in SEEDS, "NEW_LEARNING_RATE_ARM_AND_CANDIDATE")
    need(is_sha(protocol_sha) and is_sha(corpus_sha), "FROZEN_PROTOCOL_AND_CORPUS_SHA")
    need(protocol["train_dataset"]["sha256"] == corpus_sha, "BOUND_TRAIN_DATASET")
    need(protocol["training"]["seeds"] == SEEDS and protocol["training"]["updates_per_fit"] == 2048
         and protocol["training"]["max_fits"] == 2, "FIXED_TWO_PAIRED_SEED_FIT_ALLOWANCE")
    destinations = protocol["output_directories"]
    need(set(destinations) == set(SEEDS) and len(set(destinations.values())) == 2
         and all(Path(value).is_absolute() for value in destinations.values()), "DISTINCT_ABSOLUTE_CANDIDATE_OUTPUTS")
    output = Path(output).absolute()
    need(str(output) == destinations[candidate], "EXACT_CANDIDATE_OUTPUT")
    ledger = Path(protocol["global_ledger"])
    need(ledger.is_absolute() and ledger.is_dir() and not ledger.is_symlink(), "EXISTING_SHARED_LEDGER_REQUIRED")
    lock = ledger / ".allocation-lock"
    lock.mkdir()  # No wait, stale-lock removal, automatic retry or refund.
    try:
        ledger, audit, prior = validate_baseline(protocol)
        need(not any(str(output) == value.get("output") for value in prior.values()), "NO_OLD_ARM_OUTPUT_REUSE")
        records = {}
        for path in sorted(ledger.glob("fit-*.json")):
            need(path.is_file() and not path.is_symlink(), "REGULAR_GLOBAL_FIT_RECORD")
            raw = path.read_bytes()
            value = json.loads(raw)
            need(type(value.get("updates_reserved")) is int and value["updates_reserved"] > 0,
                 "UNACCOUNTED_GLOBAL_FIT")
            if value.get("arm") == ARM:
                need(raw == canonical(value) and path.name == "fit-" + hashlib.sha256(raw).hexdigest() + ".json",
                     "NEW_ARM_RESERVATION_CONTENT_IDENTITY")
                need(set(value) == RECORD_KEYS and value.get("schema") == RESERVATION_SCHEMA
                     and value.get("candidate") in SEEDS and value.get("updates_reserved") == 2048
                     and value.get("seed_index") == 0 and value.get("automatic_retries") == 0
                     and value.get("failure_releases_reservation") is False
                     and type(value.get("previous_global_fits")) is int and value["previous_global_fits"] >= 0
                     and type(value.get("previous_global_reserved_updates")) is int and value["previous_global_reserved_updates"] >= 0,
                     "EXACT_NEW_ARM_RESERVATION")
                need(value["output"] == destinations[value["candidate"]]
                     and value["global_budget_audit_sha256"] == protocol["global_budget_audit"]["sha256"]
                     and value["budget_baseline_sha256"] == protocol["budget_baseline"]["sha256"],
                     "NEW_ARM_RESERVATION_PROVENANCE")
            records[path.name] = value
        need(set(prior) <= set(records), "ORIGINAL_FITS_REMOVED")
        need(all(records[name] == value for name, value in prior.items()), "ORIGINAL_FIT_CONTENT_CHANGED")
        same = [value for value in records.values() if value.get("arm") == ARM]
        need(set(records) == set(prior) | {name for name, value in records.items() if value.get("arm") == ARM},
             "UNREVIEWED_CONCURRENT_GLOBAL_BUDGET_CHANGE")
        allowed = set(records) | {"holdout-MERO.json", "holdout-VOSEN.json", ".allocation-lock"}
        need({path.name for path in ledger.iterdir()} == allowed, "UNREVIEWED_LEDGER_ENTRY")
        expected_previous = {
            (audit["historical_target_fits"] + 6 + index,
             audit["historical_target_updates"] + 12288 + 2048 * index)
            for index in range(len(same))
        }
        need({(r["previous_global_fits"], r["previous_global_reserved_updates"]) for r in same} == expected_previous
             and len({r["candidate"] for r in same}) == len(same), "NEW_ARM_RESERVATION_SEQUENCE_CHANGED")
        need(len(same) < 2 and sum(r["updates_reserved"] for r in same) + 2048 <= 4096, "NEW_ARM_BUDGET_EXHAUSTED")
        need(not any(r["candidate"] == candidate for r in same), "FIT_ALREADY_RESERVED_NO_RETRY")
        need(all(r["training_protocol_sha256"] == protocol_sha and r["corpus_sha256"] == corpus_sha
                 and r["seed"] == SEEDS[r["candidate"]] for r in same), "NEW_ARM_IDENTITY_CHANGED")
        previous_fits = audit["historical_target_fits"] + len(records)
        previous_updates = audit["historical_target_updates"] + sum(r["updates_reserved"] for r in records.values())
        need(previous_fits + 1 <= 16 and previous_updates + 2048 <= 32768, "GLOBAL_BUDGET_EXHAUSTED")
        record = {"schema": RESERVATION_SCHEMA, "arm": ARM, "candidate": candidate,
                  "seed": SEEDS[candidate], "seed_index": 0, "training_protocol_sha256": protocol_sha,
                  "corpus_sha256": corpus_sha, "updates_reserved": 2048, "output": str(output),
                  "global_budget_audit_sha256": protocol["global_budget_audit"]["sha256"],
                  "budget_baseline_sha256": protocol["budget_baseline"]["sha256"],
                  "previous_global_fits": previous_fits, "previous_global_reserved_updates": previous_updates,
                  "automatic_retries": 0, "failure_releases_reservation": False}
        raw = canonical(record)
        path = ledger / ("fit-" + hashlib.sha256(raw).hexdigest() + ".json")
        with path.open("xb") as stream:
            os.chmod(path, 0o600)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory_fd = os.open(ledger, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return record, str(path), sha(path)
    finally:
        lock.rmdir()
