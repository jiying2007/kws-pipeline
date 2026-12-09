"""Reserve the new weak-phone fits in the existing shared exploration ledger.

This module never constructs a model. A successfully written reservation remains
consumed after any later failure; the old W1/W1R arm and its records stay closed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

ARM = "W2-native-request-phoneme-ctc-v1"
SEEDS = {"MERO": 76001, "VOSEN": 76002}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(item):
    need(isinstance(item, dict) and set(item) == {"path", "sha256", "bytes"}, "EXACT_PIN")
    path = Path(item["path"])
    need(path.is_absolute() and path.is_file() and not path.is_symlink(), "REGULAR_ABSOLUTE_PIN")
    need(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], "PIN_CHANGED")
    return json.loads(path.read_bytes())


def validate_baseline(protocol):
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
    need(baseline["schema"] == "kws-weak-phone-existing-budget-baseline-v1"
         and baseline["global_ledger"] == str(ledger)
         and baseline["global_budget_audit"] == protocol["global_budget_audit"], "BOUND_EXISTING_BASELINE")
    prior = {}
    need(len(baseline["prior_fit_records"]) == 2, "EXACT_TWO_PRIOR_FIT_PINS")
    for item in baseline["prior_fit_records"]:
        path = Path(item["path"])
        need(path.parent == ledger and path.name.startswith("fit-") and path.suffix == ".json", "ORIGINAL_FIT_PATH")
        value = pinned(item)
        need(value.get("arm") != ARM and type(value.get("updates_reserved")) is int and value["updates_reserved"] > 0,
             "BASELINE_CANNOT_HIDE_THIS_ARM")
        prior[path.name] = value
    preserved = baseline.get("preserved_non_fit_records", [])
    need(len(preserved) == 2
         and {Path(item["path"]).name for item in preserved} == {"holdout-MERO.json", "holdout-VOSEN.json"},
         "BOTH_OLD_HOLDOUT_CLAIMS_MUST_REMAIN")
    for item in preserved:
        need(Path(item["path"]).parent == ledger, "ORIGINAL_LEDGER_RECORD_PATH")
        pinned(item)
    need(len(prior) == baseline["prior_fits"] == 2
         and sum(r["updates_reserved"] for r in prior.values()) == baseline["prior_reserved_updates"] == 4096,
         "TWO_COMPLETED_PRIOR_FITS_MUST_REMAIN")
    return ledger, audit, prior


def reserve_fit(protocol, protocol_sha, corpus_sha, candidate, output):
    """Reserve exactly one candidate once; return identity, ledger path, SHA."""
    need(protocol.get("arm") == ARM and candidate in SEEDS, "NEW_WEAK_PHONE_ARM_AND_CANDIDATE")
    for value in (protocol_sha, corpus_sha):
        need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "FROZEN_PROTOCOL_AND_CORPUS_SHA")
    need(protocol["train_dataset"]["sha256"] == corpus_sha, "BOUND_TRAIN_DATASET")
    need(protocol["training"]["seeds"] == SEEDS and protocol["training"]["updates_per_fit"] == 2048
         and protocol["training"]["max_fits"] == 2, "FIXED_TWO_FIT_ALLOWANCE")
    output = Path(output).absolute()
    need(str(output) == protocol["output_directories"][candidate], "EXACT_CANDIDATE_OUTPUT")
    ledger = Path(protocol["global_ledger"])
    need(ledger.is_absolute() and ledger.is_dir() and not ledger.is_symlink(), "EXISTING_SHARED_LEDGER_REQUIRED")
    lock = ledger / ".allocation-lock"
    lock.mkdir()
    try:
        # Validate the old records under the same allocation lock used by W1.
        ledger, audit, prior = validate_baseline(protocol)
        records = {}
        for path in sorted(ledger.glob("fit-*.json")):
            need(path.is_file() and not path.is_symlink(), "REGULAR_GLOBAL_FIT_RECORD")
            raw = path.read_bytes()
            record = json.loads(raw)
            need(type(record.get("updates_reserved")) is int and record["updates_reserved"] > 0,
                 "UNACCOUNTED_GLOBAL_FIT")
            if record.get("arm") == ARM:
                need(raw == canonical(record)
                     and path.name == "fit-" + hashlib.sha256(raw).hexdigest() + ".json",
                     "NEW_ARM_RESERVATION_CONTENT_IDENTITY")
                need(record.get("schema") == "kws-weak-phone-fit-reservation-v1"
                     and record.get("candidate") in SEEDS and record.get("updates_reserved") == 2048
                     and record.get("seed_index") == 0 and record.get("automatic_retries") == 0
                     and record.get("failure_releases_reservation") is False,
                     "EXACT_NEW_ARM_RESERVATION")
                need(record.get("output") == protocol["output_directories"][record["candidate"]]
                     and record.get("global_budget_audit_sha256") == protocol["global_budget_audit"]["sha256"]
                     and record.get("budget_baseline_sha256") == protocol["budget_baseline"]["sha256"],
                     "NEW_ARM_RESERVATION_PROVENANCE")
            records[path.name] = record
        need(set(prior) <= set(records), "ORIGINAL_FITS_REMOVED")
        need(all(records[name] == value for name, value in prior.items()), "ORIGINAL_FIT_CONTENT_CHANGED")
        same = [r for r in records.values() if r.get("arm") == ARM]
        need(set(records) == set(prior) | {name for name, r in records.items() if r.get("arm") == ARM},
             "UNREVIEWED_CONCURRENT_GLOBAL_BUDGET_CHANGE")
        need(len(same) < 2 and sum(r["updates_reserved"] for r in same) + 2048 <= 4096, "NEW_ARM_BUDGET_EXHAUSTED")
        need(not any(r.get("candidate") == candidate for r in same), "FIT_ALREADY_RESERVED_NO_RETRY")
        need(all(r.get("training_protocol_sha256") == protocol_sha and r.get("corpus_sha256") == corpus_sha
                 and r.get("seed") == SEEDS[r["candidate"]] for r in same), "NEW_ARM_IDENTITY_CHANGED")
        previous_fits = audit["historical_target_fits"] + len(records)
        previous_updates = audit["historical_target_updates"] + sum(r["updates_reserved"] for r in records.values())
        need(previous_fits + 1 <= 16 and previous_updates + 2048 <= 32768, "GLOBAL_BUDGET_EXHAUSTED")
        record = {"schema": "kws-weak-phone-fit-reservation-v1", "arm": ARM, "candidate": candidate,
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
