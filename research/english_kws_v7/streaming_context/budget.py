"""Four independent W7/W8 reservations in the original shared global ledger.

Import and validate_baseline are read-only. Only reserve_fit mutates a ledger;
its tests use temporary fixtures. No model, training, freeze or refund API.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

GROUP_ARM = ARM = "W7-W8-streaming-context-native-request-ctc-v1"
ARMS = {"W7": "W7-content-window-native-request-ctc-v1",
        "W8": "W8-known-prefix-blank-native-request-ctc-v1"}
SEEDS = {"MERO": 76001, "VOSEN": 76002}
PROTOCOL_SCHEMA = "kws-streaming-context-training-protocol-v1"
BASELINE_SCHEMA = "kws-streaming-context-existing-budget-baseline-v1"
RESERVATION_SCHEMA = "kws-streaming-context-fit-reservation-v1"
PRIOR_SEEDS = {
    "W1R-short-input-native-pcm-v2": {"MERO": 75001, "VOSEN": 75002},
    "W2-native-request-phoneme-ctc-v1": dict(SEEDS),
    "W3-target-normalized-native-request-ctc-v1": dict(SEEDS),
    "W4-frame-ctc-lr10-native-request-v1": dict(SEEDS),
    "W5-frame-ctc-lr30-native-request-v1": dict(SEEDS),
    "W6-frame-ctc-lr30-stepdown-native-request-v1": dict(SEEDS),
}
PRIOR_CANONICAL_SCHEMAS = {
    "W2-native-request-phoneme-ctc-v1": "kws-weak-phone-fit-reservation-v1",
    "W3-target-normalized-native-request-ctc-v1": "kws-request-normalized-fit-reservation-v1",
    "W4-frame-ctc-lr10-native-request-v1": "kws-learning-rate-fit-reservation-v1",
    "W5-frame-ctc-lr30-native-request-v1": "kws-step-size-fit-reservation-v1",
    "W6-frame-ctc-lr30-stepdown-native-request-v1": "kws-step-size-fit-reservation-v1",
}
PRIOR_CONTRASTS = {
    "W5-frame-ctc-lr30-native-request-v1": "W5",
    "W6-frame-ctc-lr30-stepdown-native-request-v1": "W6",
}
PRIOR_RECORD_KEYS = {
    "schema", "arm", "candidate", "seed", "seed_index", "training_protocol_sha256",
    "corpus_sha256", "updates_reserved", "output", "global_budget_audit_sha256",
    "budget_baseline_sha256", "previous_global_fits", "previous_global_reserved_updates",
    "automatic_retries", "failure_releases_reservation",
}
RECORD_KEYS = PRIOR_RECORD_KEYS | {"contrast"}


def need(ok, message):
    if not ok:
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
    need(isinstance(item, dict) and set(item) == {"path", "bytes", "sha256"}, "EXACT_PIN")
    need(type(item["bytes"]) is int and item["bytes"] >= 0 and is_sha(item["sha256"]), "EXACT_PIN_SIZE_AND_SHA")
    path = Path(item["path"])
    need(path.is_absolute() and path.is_file() and not path.is_symlink(), "REGULAR_ABSOLUTE_PIN")
    raw = path.read_bytes()
    need(len(raw) == item["bytes"] and hashlib.sha256(raw).hexdigest() == item["sha256"], "PIN_CHANGED")
    return json.loads(raw)


def validate_baseline(protocol):
    """Read-only check; allocation repeats it entirely under the same lock."""
    ledger = Path(protocol["global_ledger"])
    need(ledger.is_absolute() and ledger.is_dir() and not ledger.is_symlink(), "EXISTING_SHARED_LEDGER_REQUIRED")
    audit = pinned(protocol["global_budget_audit"])
    need(audit["schema"] == "kws-dualwakeword-global-budget-audit-v1"
         and audit["ledger_absolute_path"] == str(ledger)
         and audit["global_max_fits"] == 16 and audit["global_max_updates"] == 32768,
         "ORIGINAL_GLOBAL_BUDGET")
    need(all(type(audit[key]) is int and audit[key] >= 0
             for key in ("historical_target_fits", "historical_target_updates")), "NONNEGATIVE_HISTORICAL_BUDGET")
    baseline = pinned(protocol["budget_baseline"])
    need(baseline["schema"] == BASELINE_SCHEMA and baseline["global_ledger"] == str(ledger)
         and baseline["global_budget_audit"] == protocol["global_budget_audit"], "BOUND_STREAMING_CONTEXT_EXISTING_BASELINE")
    need(len(baseline["prior_fit_records"]) == 12, "EXACT_TWELVE_PRIOR_FIT_PINS")
    prior, pairs = {}, set()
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
             "EXACT_W1R_W2_W3_W4_W5_W6_PRIOR_CANDIDATE_PAIRS")
        if arm in PRIOR_CANONICAL_SCHEMAS:
            label = arm.split("-", 1)[0]
            need(set(value) == (RECORD_KEYS if arm in PRIOR_CONTRASTS else PRIOR_RECORD_KEYS)
                 and (arm not in PRIOR_CONTRASTS or value.get("contrast") == PRIOR_CONTRASTS[arm])
                 and value.get("schema") == PRIOR_CANONICAL_SCHEMAS[arm]
                 and type(value.get("seed_index")) is int
                 and type(value.get("automatic_retries")) is int and value["automatic_retries"] == 0
                 and value.get("failure_releases_reservation") is False
                 and is_sha(value.get("budget_baseline_sha256"))
                 and type(value.get("previous_global_fits")) is int and value["previous_global_fits"] >= 0
                 and type(value.get("previous_global_reserved_updates")) is int and value["previous_global_reserved_updates"] >= 0
                 and isinstance(value.get("output"), str) and Path(value["output"]).is_absolute(),
                 "ORIGINAL_" + label + "_EXACT_RESERVATION_SCHEMA")
            raw = canonical(value)
            need(hashlib.sha256(raw).hexdigest() == item["sha256"]
                 and path.name == "fit-" + item["sha256"] + ".json", "ORIGINAL_" + label + "_CANONICAL_RESERVATION")
        # W1R's original legacy filename scheme is preserved verbatim.
        prior[path.name] = value
        pairs.add((arm, candidate))
    need(pairs == {(arm, candidate) for arm in PRIOR_SEEDS for candidate in SEEDS}
         and len(prior) == baseline["prior_fits"] == 12
         and sum(v["updates_reserved"] for v in prior.values()) == baseline["prior_reserved_updates"] == 24576,
         "TWELVE_PRIOR_FITS_AND_24576_UPDATES_MUST_REMAIN")
    for arm, offset in (("W2-native-request-phoneme-ctc-v1", 2),
                        ("W3-target-normalized-native-request-ctc-v1", 4),
                        ("W4-frame-ctc-lr10-native-request-v1", 6)):
        values = [v for v in prior.values() if v["arm"] == arm]
        expected = {(audit["historical_target_fits"] + offset + i,
                     audit["historical_target_updates"] + 2048 * (offset + i)) for i in range(2)}
        need({(v["previous_global_fits"], v["previous_global_reserved_updates"]) for v in values} == expected,
             "PRIOR_ARM_RESERVATION_SEQUENCE_CHANGED")
        need(all(len({v[key] for v in values}) == 1 for key in ("training_protocol_sha256", "corpus_sha256", "budget_baseline_sha256"))
             and len({v["output"] for v in values}) == 2, "PRIOR_ARM_IDENTITY_CHANGED")
    # W5 and W6 were four fits under one shared protocol/baseline. Preserve
    # their original allocation order, including any legal interleaving.
    values = [v for v in prior.values() if v["arm"] in PRIOR_CONTRASTS]
    expected = {(audit["historical_target_fits"] + 8 + i,
                 audit["historical_target_updates"] + 16384 + 2048 * i) for i in range(4)}
    need({(v["previous_global_fits"], v["previous_global_reserved_updates"]) for v in values} == expected,
         "PRIOR_W5_W6_SHARED_RESERVATION_SEQUENCE_CHANGED")
    need(all(len({v[key] for v in values}) == 1 for key in
             ("training_protocol_sha256", "corpus_sha256", "budget_baseline_sha256"))
         and len({str(Path(v["output"]).resolve()) for v in values}) == 4,
         "PRIOR_W5_W6_SHARED_IDENTITY_CHANGED")
    preserved = baseline.get("preserved_non_fit_records", [])
    need(len(preserved) == 2 and {Path(p["path"]).name for p in preserved} == {"holdout-MERO.json", "holdout-VOSEN.json"},
         "BOTH_OLD_HOLDOUT_CLAIMS_MUST_REMAIN")
    for item in preserved:
        path = Path(item["path"])
        need(path.parent == ledger, "ORIGINAL_LEDGER_CLAIM_PATH")
        value = pinned(item)
        need(value.get("schema") == "kws-weak-holdout-once-v2"
             and value.get("arm") == "W1R-short-input-native-pcm-v2"
             and value.get("candidate") == path.stem.removeprefix("holdout-") and value.get("retry_allowed") is False,
             "ORIGINAL_HOLDOUT_ONCE_CLAIMS_NO_PAYLOAD_ACCESS")
    return ledger, audit, prior


def reserve_fit(protocol, protocol_sha, corpus_sha, contrast, candidate, output):
    """One (contrast,candidate) once; return (record, absolute path, file SHA)."""
    need(protocol.get("schema") == PROTOCOL_SCHEMA and protocol.get("arm") == GROUP_ARM
         and contrast in ARMS and candidate in SEEDS, "NEW_STREAMING_CONTEXT_STUDY_AND_PAIR")
    need(is_sha(protocol_sha) and is_sha(corpus_sha)
         and protocol["train_dataset"]["sha256"] == corpus_sha, "BOUND_PROTOCOL_AND_TRAIN_DATASET")
    need(protocol["training"]["seeds"] == SEEDS
         and type(protocol["training"]["updates_per_fit"]) is int and protocol["training"]["updates_per_fit"] == 2048
         and type(protocol["training"]["max_fits"]) is int and protocol["training"]["max_fits"] == 4,
         "FIXED_FOUR_PAIRED_SEED_FIT_ALLOWANCE")
    need(set(protocol["contrasts"]) == set(ARMS)
         and all(protocol["contrasts"][name]["arm"] == arm for name, arm in ARMS.items()), "TWO_DISTINCT_PREDECLARED_CONTRAST_ARMS")
    outputs = protocol["output_directories"]
    need(set(outputs) == set(ARMS) and all(set(outputs[name]) == set(SEEDS) for name in ARMS), "EXACT_FOUR_OUTPUT_PAIRS")
    destinations = {(name, word): outputs[name][word] for name in ARMS for word in SEEDS}
    need(all(isinstance(value, str) and Path(value).is_absolute() and str(Path(value).resolve()) == value for value in destinations.values())
         and len(set(destinations.values())) == 4, "FOUR_DISTINCT_CANONICAL_ABSOLUTE_OUTPUTS")
    output = Path(output).absolute()
    need(str(output) == destinations[(contrast, candidate)], "EXACT_CONTRAST_CANDIDATE_OUTPUT")
    ledger = Path(protocol["global_ledger"])
    need(ledger.is_absolute() and ledger.is_dir() and not ledger.is_symlink(), "EXISTING_SHARED_LEDGER_REQUIRED")
    lock = ledger / ".allocation-lock"
    lock.mkdir()  # Atomic, fail-fast; never remove another allocator's lock.
    try:
        ledger, audit, prior = validate_baseline(protocol)
        old_outputs = {str(Path(v["output"]).resolve()) for v in prior.values() if isinstance(v.get("output"), str)}
        need(not old_outputs.intersection(destinations.values()), "NO_OLD_ARM_OUTPUT_REUSE")
        records = {}
        for path in sorted(ledger.glob("fit-*.json")):
            need(path.is_file() and not path.is_symlink(), "REGULAR_GLOBAL_FIT_RECORD")
            raw = path.read_bytes()
            value = json.loads(raw)
            need(type(value.get("updates_reserved")) is int and value["updates_reserved"] > 0, "UNACCOUNTED_GLOBAL_FIT")
            if value.get("arm") in ARMS.values():
                need(raw == canonical(value) and path.name == "fit-" + hashlib.sha256(raw).hexdigest() + ".json", "NEW_RESERVATION_CONTENT_IDENTITY")
                need(set(value) == RECORD_KEYS and value.get("schema") == RESERVATION_SCHEMA
                     and value.get("contrast") in ARMS and value.get("candidate") in SEEDS
                     and value["arm"] == ARMS[value["contrast"]] and value["updates_reserved"] == 2048
                     and type(value.get("seed_index")) is int and value["seed_index"] == 0
                     and type(value.get("automatic_retries")) is int and value["automatic_retries"] == 0
                     and value.get("failure_releases_reservation") is False
                     and type(value.get("previous_global_fits")) is int and value["previous_global_fits"] >= 0
                     and type(value.get("previous_global_reserved_updates")) is int and value["previous_global_reserved_updates"] >= 0,
                     "EXACT_NEW_CONTRAST_RESERVATION_SCHEMA")
                need(value["seed"] == SEEDS[value["candidate"]]
                     and value["output"] == destinations[(value["contrast"], value["candidate"])]
                     and value["global_budget_audit_sha256"] == protocol["global_budget_audit"]["sha256"]
                     and value["budget_baseline_sha256"] == protocol["budget_baseline"]["sha256"]
                     and value["training_protocol_sha256"] == protocol_sha and value["corpus_sha256"] == corpus_sha,
                     "NEW_CONTRAST_IDENTITY_CHANGED")
            records[path.name] = value
        need(set(prior) <= set(records), "ORIGINAL_FITS_REMOVED")
        need(all(records[name] == value for name, value in prior.items()), "ORIGINAL_FIT_CONTENT_CHANGED")
        new = [v for v in records.values() if v.get("arm") in ARMS.values()]
        need(set(records) == set(prior) | {name for name, v in records.items() if v.get("arm") in ARMS.values()},
             "UNREVIEWED_CONCURRENT_GLOBAL_BUDGET_CHANGE")
        allowed = set(records) | {"holdout-MERO.json", "holdout-VOSEN.json", ".allocation-lock"}
        need({path.name for path in ledger.iterdir()} == allowed, "UNREVIEWED_LEDGER_ENTRY")
        expected = {(audit["historical_target_fits"] + 12 + i,
                     audit["historical_target_updates"] + 24576 + 2048 * i) for i in range(len(new))}
        need({(v["previous_global_fits"], v["previous_global_reserved_updates"]) for v in new} == expected
             and len({(v["contrast"], v["candidate"]) for v in new}) == len(new), "NEW_RESERVATION_SEQUENCE_CHANGED")
        need(not any(v["contrast"] == contrast and v["candidate"] == candidate for v in new), "FIT_ALREADY_RESERVED_NO_RETRY")
        need(len(new) < 4 and sum(v["updates_reserved"] for v in new) + 2048 <= 8192
             and sum(v["contrast"] == contrast for v in new) < 2, "NEW_FOUR_FIT_STUDY_BUDGET_EXHAUSTED")
        previous_fits = audit["historical_target_fits"] + len(records)
        previous_updates = audit["historical_target_updates"] + sum(v["updates_reserved"] for v in records.values())
        need(previous_fits + 1 <= 16 and previous_updates + 2048 <= 32768, "GLOBAL_BUDGET_EXHAUSTED")
        value = {"schema": RESERVATION_SCHEMA, "arm": ARMS[contrast], "contrast": contrast,
                 "candidate": candidate, "seed": SEEDS[candidate], "seed_index": 0,
                 "training_protocol_sha256": protocol_sha, "corpus_sha256": corpus_sha,
                 "updates_reserved": 2048, "output": str(output),
                 "global_budget_audit_sha256": protocol["global_budget_audit"]["sha256"],
                 "budget_baseline_sha256": protocol["budget_baseline"]["sha256"],
                 "previous_global_fits": previous_fits, "previous_global_reserved_updates": previous_updates,
                 "automatic_retries": 0, "failure_releases_reservation": False}
        raw = canonical(value)
        path = ledger / ("fit-" + hashlib.sha256(raw).hexdigest() + ".json")
        with path.open("xb") as stream:
            os.chmod(path, 0o600)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(ledger, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return value, str(path), sha(path)
    finally:
        lock.rmdir()
