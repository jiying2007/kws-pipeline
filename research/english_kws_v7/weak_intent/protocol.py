"""Prospective positive-intent / unlabeled-consistency research contract.

No speech evidence is upgraded by this protocol.  Its products are deliberately
incompatible with the qualified exploration/G5 model schemas.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from research.english_kws_v7.exploration.common import (
    canonical, digest, is_digest, member, need, read_json, write_once,
)

SCHEMA = "kws-weak-intent-protocol-v1"
MODEL_SCHEMA = "kws-weak-intent-trained-model-v1"
CORPUS_SCHEMA = "kws-weak-intent-corpus-v1"
CONDITIONS = ("MERO", "VOSEN", "MIRO", "NERO", "MEMO", "BOSEN_S", "BOSEN_Z",
              "VOZEN", "OPEN_HEY", "OPEN_PLAIN", "HEY", "PARTIAL")
CANDIDATES = {"MERO": 2, "VOSEN": 1}
SEEDS = {"MERO": 75001, "VOSEN": 75002}
CHECKPOINTS = (192, 512, 1024, 2048)
ARM = "W1-positive-intent-unlabeled-consistency-v1"
RECOVERY_SCHEMA = "kws-weak-intent-recovery-protocol-v2"
RECOVERY_MODEL_SCHEMA = "kws-weak-intent-recovery-trained-model-v2"
RECOVERY_CORPUS_SCHEMA = "kws-weak-intent-recovery-corpus-v2"
RECOVERY_ARM = "W1R-short-input-native-pcm-v2"
POINT = {"decoder": "ctc-sequence-score-v1", "min_window_frames": 3,
         "max_window_frames": 160, "cooldown_samples": 16000,
         "score_threshold": 0.0, "min_complete_margin": 0.0}
SPEC = {
    "arm": ARM, "scope": "generation_intent_diagnostic_only",
    "speech_evidence_status": "UNKNOWN", "source_qualification_id": None,
    "human_gold": False, "promotion_allowed": False, "synthetic_research_qualified": False,
    "architecture": "causal-fsmn-ctc-v1-43876",
    "train_sources": 8, "holdout_sources": 4, "conditions": list(CONDITIONS),
    "repetitions": 1, "max_fits": 2, "updates_per_fit": 2048, "max_total_updates": 4096,
    "cohort_policy": "all 144 native generations returned before either fit; no replacement",
    "maximum_native_duration_seconds": 8,
    "global_max_fits": 16, "global_max_updates": 32768,
    "seed_schedule": SEEDS, "checkpoints": list(CHECKPOINTS), "selected_step": 2048,
    "selection": "fixed final step; holdout is never used for selection",
    "optimizer": {"name": "AdamW", "learning_rate": .00012, "weight_decay": .001,
                  "max_grad_norm": 5.0},
    "loss": {"weak_positive": "ctc + softplus(0.5 - 4*margin)",
             "procedural_nonspeech": "0.35*blank + softplus(0.5 + 4*margin)",
             "supervised_weight": .5, "consistency_weight": .05,
             "consistency": "mean squared softmax difference; symmetric stop gradient",
             "unlabeled_blank_loss": False, "unlabeled_pseudo_labels": False},
    "augmentation": {"gain": [.75, 1.0, 1.25], "noise_snr_db": [20.0, 35.0],
                     "time_axis_changed": False},
    "procedural_nonspeech": {"recipe": "independent-gaussian-uniform-silence-v1",
                             "duration_samples": 32000, "train_seed_base": 7501000,
                             "holdout_seed_base": 7600000, "holdout_count": 12,
                             "silence_scope": "repeated fixed control; never independent samples"},
    "working_point": POINT, "working_point_selection": False,
    "parity_atol": .0002, "parity_rtol": .0002,
    "automatic_retries": 0,
}
RECOVERY_SPEC = {
    **SPEC, "arm": RECOVERY_ARM,
    "recovery_timing": "post_generation_pre_fit",
    "input_geometry": {"minimum_pcm_samples": 832, "minimum_frames": 3,
                       "maximum_pcm_samples": 256000, "n_fft": 512, "win_length": 400,
                       "hop_length": 160, "mel_bands": 40, "center": False,
                       "ctc_tokens": [1, 2, 3], "waveform_modification": "none"},
    "recovery_scope": "short-input reader and weak frontend only; original FAILED remains FAILED",
}
RECOVERY_REFS = ("source_protocol", "source_custody_input", "incomplete_corpus", "failed_terminal",
                 "custody_stderr", "source_configuration", "original_implementation_retention")


def is_recovery(protocol):
    return protocol.get("schema") == RECOVERY_SCHEMA


def model_schema(protocol):
    return RECOVERY_MODEL_SCHEMA if is_recovery(protocol) else MODEL_SCHEMA


def candidate_id(protocol, candidate):
    return "weak-hey-" + candidate.lower() + ("-w1r" if is_recovery(protocol) else "-w1")


def recovery_identity(protocol):
    if not is_recovery(protocol):
        return {}
    return {"source_protocol_sha256": protocol["recovery"]["source_protocol_sha256"],
            "recovery_binding_sha256": digest(canonical(protocol["recovery"]))}


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def pinned(path, expected):
    need(is_digest(expected) and file_sha(path) == expected, "EXTERNAL_FILE_PIN_MISMATCH")
    return read_json(path)


def json_member(root, ref):
    need(type(ref) is dict and set(ref) == {"path", "sha256"}, "EXACT_FILE_REFERENCE_REQUIRED")
    raw = member(root, ref["path"], ref["sha256"])
    return json.loads(raw, object_pairs_hook=_unique,
                      parse_constant=lambda _: need(False, "NONFINITE_JSON"))


def _unique(pairs):
    value = {}
    for key, item in pairs:
        need(key not in value, "DUPLICATE_JSON_KEY")
        value[key] = item
    return value


def relative_path(root, value):
    need(type(value) is str and value and "\\" not in value, "RELATIVE_PATH_REQUIRED")
    path = PurePosixPath(value)
    need(not path.is_absolute() and all(x not in ("", ".", "..") for x in path.parts), "UNSAFE_PATH")
    base = Path(root).resolve()
    resolved = base.joinpath(*path.parts)
    need(all(not base.joinpath(*path.parts[:i]).is_symlink() for i in range(1, len(path.parts) + 1)),
         "SYMLINK_PATH")
    need(resolved.resolve().is_relative_to(base), "ESCAPING_PATH")
    return resolved


def implementation_pins():
    paths = [HERE / name for name in ("protocol.py", "train.py", "replay.py", "v7_weak_scored_replay.c")]
    paths += [ROOT / "training/english_kws_dual_track_v7_train.py"]
    paths += [HERE.parent / name for name in ("v7_kws_stream.c", "v7_kws_stream.h", "v7_ctc.c",
              "v7_ctc.h", "v7_ctc_scored.c", "v7_ctc_scored.h", "v7_kws_scored.c", "v7_kws_scored.h",
              "v7_ctc_scored.py", "exploration/common.py")]
    return {path.relative_to(ROOT).as_posix(): file_sha(path) for path in paths}


def _lineage_ids(document):
    found = set()
    if isinstance(document, dict):
        for key, value in document.items():
            if key == "ancestor_ids" and isinstance(value, list):
                found.update(x for x in value if isinstance(x, str))
            if key in ("source_parent", "speaker_parent") and isinstance(value, str):
                found.add(value)
            if key in ("known_prior_VCTK_parents", "numeric_collision_conservative_avoidance") and isinstance(value, list):
                found.update("vctk-speaker:" + x for x in value if isinstance(x, str) and re.fullmatch(r"p[0-9]+", x))
            found.update(_lineage_ids(value))
    elif isinstance(document, list):
        for value in document:
            found.update(_lineage_ids(value))
    return found


def validate_design(design, root):
    need(design.get("schema") == "kws-weak-intent-design-v1", "WEAK_DESIGN_SCHEMA")
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,100}", design.get("study_id", "")), "STUDY_ID")
    excluded = json_member(root, design["source_exclusions"])
    need(excluded.get("schema") == "kws-weak-intent-excluded-ancestors-v1", "EXCLUSION_SCHEMA")
    exclusions = excluded.get("ancestor_ids")
    need(type(exclusions) is list and exclusions and len(exclusions) == len(set(exclusions))
         and all(type(x) is str and x for x in exclusions), "ACTUAL_ANCESTRY_EXCLUSION_LIST_REQUIRED")
    originals = excluded.get("input_manifests")
    need(type(originals) is list and originals, "EXCLUSION_ORIGINAL_MANIFESTS_REQUIRED")
    observed = set()
    for ref in originals:
        observed.update(_lineage_ids(json_member(root, ref)))
    observed_vctk = {x for x in observed if x.startswith("vctk-speaker:")}
    need(observed_vctk and observed_vctk <= set(exclusions), "EXCLUSIONS_OMIT_ORIGINAL_ANCESTORS")
    sources = design.get("sources")
    need(type(sources) is list and len(sources) == 12, "TWELVE_SOURCE_ROOTS_REQUIRED")
    ids, ancestors, families, source_map = set(), set(), set(), {}
    for source in sources:
        sid = source.get("source_id")
        need(type(sid) is str and sid and sid not in ids, "UNIQUE_SOURCE_ID")
        ids.add(sid)
        need(source.get("role") in ("train", "holdout"), "SOURCE_ROLE")
        family = source.get("engine_family")
        need(type(family) is str and family, "ENGINE_FAMILY")
        families.add(family)
        roots = source.get("ancestor_ids")
        need(type(roots) is list and roots and len(set(roots)) == len(roots)
             and all(type(x) is str and x for x in roots), "COMPLETE_ANCESTRY_REQUIRED")
        need(not set(roots) & (ancestors | set(exclusions)), "SOURCE_ANCESTRY_REUSE_OR_RESERVED")
        ancestors.update(roots)
        speaker = source.get("speaker_key")
        need(type(speaker) is str and re.fullmatch(r"(?:VCTK_)?p[0-9]+", speaker), "PHYSICAL_VCTK_PARENT_REQUIRED")
        physical_speaker = speaker.removeprefix("VCTK_")
        need("vctk-speaker:" + physical_speaker in roots, "PHYSICAL_VCTK_PARENT_REQUIRED")
        ref = source["speaker_map"]
        raw_mapping = member(root, ref["path"], ref["sha256"])
        if raw_mapping.lstrip().startswith(b"{"):
            mapping = json.loads(raw_mapping, object_pairs_hook=_unique)
        else:
            pairs = [line.rsplit(None, 1) for line in raw_mapping.decode().splitlines() if line.strip()]
            mapping = {key: int(value) for key, value in pairs}
            need(len(mapping) == len(pairs), "DUPLICATE_NATIVE_SPEAKER_MAP")
        native_key = speaker if speaker in mapping else physical_speaker if physical_speaker in mapping else "VCTK_" + physical_speaker
        need(type(source.get("native_sid")) is int and source["native_sid"] >= 0
             and type(mapping.get(native_key)) is int and mapping[native_key] == source["native_sid"],
             "ACTUAL_SPEAKER_MAP_MISMATCH")
        source_map[sid] = source
    need(len(families) == 2, "TWO_ENGINE_FAMILIES_REQUIRED")
    runtimes = design.get("runtimes")
    need(type(runtimes) is list and len(runtimes) == 2 and
         {r.get("engine_family") for r in runtimes} == families, "COMPLETE_NATIVE_RUNTIME_ROSTER")
    need(len({r["acoustic_model"]["sha256"] for r in runtimes}) == 2,
         "ENGINE_FAMILIES_CANNOT_ALIAS_ONE_ACOUSTIC_CHECKPOINT")
    for runtime in runtimes:
        for ref in [runtime[k] for k in ("acoustic_model", "vocoder_model", "runner")] + runtime.get("assets", []):
            need(type(ref) is dict and set(ref) == {"path", "sha256"}, "NATIVE_ASSET_REFERENCE")
            asset = relative_path(root, ref["path"])
            need(asset.is_file() and is_digest(ref["sha256"]) and file_sha(asset) == ref["sha256"], "ACTUAL_NATIVE_ASSET_PIN")
    for role, count in (("train", 8), ("holdout", 4)):
        selected = [s for s in sources if s["role"] == role]
        need(len(selected) == count and Counter(s["engine_family"] for s in selected) ==
             Counter({family: count // 2 for family in families}), "BALANCED_ROLE_ENGINE_SOURCES")
    rows = design.get("rows")
    need(type(rows) is list and len(rows) == 144, "COMPLETE_144_ROW_DESIGN")
    row_ids, crossing = set(), Counter()
    for row in rows:
        rid = row.get("row_id")
        need(type(rid) is str and re.fullmatch(r"[A-Za-z0-9_-]+", rid) and rid not in row_ids, "UNIQUE_SAFE_ROW_ID")
        row_ids.add(rid)
        need(row.get("source_id") in source_map and row.get("condition_id") in CONDITIONS, "ROW_SOURCE_CONDITION")
        crossing[row["source_id"], row["condition_id"]] += 1
        need(type(row.get("generation_intent")) is str and row["generation_intent"], "INTENT_REQUIRED")
        tokens = row.get("native_input_ids")
        need(type(tokens) is list and tokens and all(type(x) is int and 0 <= x < 100000 for x in tokens), "NATIVE_IDS_REQUIRED")
        need(type(row.get("seed")) is int and 0 <= row["seed"] < 2**32, "NATIVE_SEED_REQUIRED")
        if row["condition_id"] == "PARTIAL":
            need(row.get("partial_family") in CANDIDATES, "PARTIAL_FAMILY_REQUIRED")
    need(all(crossing[sid, cond] == 1 for sid in ids for cond in CONDITIONS), "COMPLETE_SOURCE_CONDITION_CROSSING")
    for role in ("train", "holdout"):
        for family in families:
            partials = [r["partial_family"] for r in rows if r["condition_id"] == "PARTIAL"
                        and source_map[r["source_id"]]["role"] == role
                        and source_map[r["source_id"]]["engine_family"] == family]
            need(partials.count("MERO") == partials.count("VOSEN"), "BALANCED_PARTIAL_FAMILIES")
    relative_path(root, design["generation_output_directory"])
    return source_map, {r["row_id"]: r for r in rows}


def validate_budget_audit(audit, root, ledger):
    need(audit.get("schema") == "kws-dualwakeword-global-budget-audit-v1"
         and audit.get("ledger_absolute_path") == str(Path(ledger).resolve())
         and audit.get("global_max_fits") == 16 and audit.get("global_max_updates") == 32768,
         "EXPLICIT_GLOBAL_BUDGET_AUDIT_REQUIRED")
    for name in ("historical_target_fits", "historical_target_updates", "implementation_fixture_updates"):
        need(type(audit.get(name)) is int and audit[name] >= 0, "EXPLICIT_PRIOR_EXECUTION_COUNTS_REQUIRED")
    need(audit["historical_target_updates"] <= 32768 and audit["historical_target_fits"] <= 16,
         "PRIOR_BUDGET_ALREADY_EXHAUSTED")
    need(type(audit.get("evidence")) is list and audit["evidence"], "GLOBAL_BUDGET_ORIGINAL_EVIDENCE_REQUIRED")
    for ref in audit["evidence"]:
        path = Path(ref["path"])
        if path.is_absolute():
            need(path.resolve().is_relative_to(Path(root).resolve()), "AUDIT_EVIDENCE_OUTSIDE_ROOT")
            path = path.resolve().relative_to(Path(root).resolve())
        raw = member(root, path.as_posix(), ref["sha256"])
        need("bytes" not in ref or ref["bytes"] == len(raw), "AUDIT_EVIDENCE_BYTE_COUNT")
    return audit


def validate_procedural_seeds(spec):
    noise = spec["procedural_nonspeech"]
    train_seeds = set(range(noise["train_seed_base"] + 1,
                            noise["train_seed_base"] + 1 + spec["updates_per_fit"]))
    holdout_seeds = set(range(noise["holdout_seed_base"], noise["holdout_seed_base"] + noise["holdout_count"]))
    need(train_seeds.isdisjoint(holdout_seeds), "TRAIN_HOLDOUT_PROCEDURAL_SEED_REUSE")


def freeze(design_path, root, ledger, budget_audit_path, budget_audit_sha, output):
    validate_procedural_seeds(SPEC)
    design = read_json(design_path)
    validate_design(design, root)
    generation_dir = relative_path(root, design["generation_output_directory"])
    need(not generation_dir.exists() or not any(generation_dir.iterdir()), "FREEZE_BEFORE_FIRST_GENERATION")
    ledger = Path(ledger).resolve()
    need(not ledger.is_symlink(), "REGULAR_GLOBAL_LEDGER")
    audit = validate_budget_audit(pinned(budget_audit_path, budget_audit_sha), root, ledger)
    need(not ledger.exists() or not list(ledger.glob("fit-*.json")), "BUDGET_BASELINE_MUST_PRECEDE_NEW_LEDGER_ENTRIES")
    value = {"schema": SCHEMA, **SPEC, "design": design,
             "design_file_sha256": file_sha(design_path), "global_ledger": str(ledger),
             "global_budget_audit": audit, "global_budget_audit_sha256": budget_audit_sha,
             "global_budget_audit_path": str(Path(budget_audit_path).resolve()),
             "implementation_sha256": implementation_pins()}
    write_once(output, value)
    return file_sha(output)


def validate_recovery_binding(document, root):
    """Metadata/custody identities only: never open a corpus WAV or native array.

    The original protocol's code pins are checked against retained original
    bytes. It is not reinterpreted as having run the revised implementation.
    Actual native-to-PCM validation belongs to validate_corpus(role=...).
    """
    recovery = document.get("recovery")
    need(type(recovery) is dict and recovery.get("schema") == "kws-w1-short-input-recovery-binding-v2"
         and recovery.get("original_status") == "FAILED_NO_RETRY", "EXPLICIT_W1R_RECOVERY_BINDING")
    original = json_member(root, recovery["source_protocol"])
    source_sha = recovery["source_protocol"]["sha256"]
    need(recovery.get("source_protocol_sha256") == source_sha and original.get("schema") == SCHEMA
         and all(original.get(k) == v for k, v in SPEC.items()), "ORIGINAL_W1_PROTOCOL_AND_SPEC_REQUIRED")
    retained = json_member(root, recovery["original_implementation_retention"])
    need(retained.get("schema") == "kws-w1-original-implementation-retention-v1"
         and retained.get("original_protocol") == recovery["source_protocol"], "ORIGINAL_CODE_RETENTION_BINDING")
    files = retained.get("files")
    old_pins = original.get("implementation_sha256")
    need(type(files) is list and type(old_pins) is dict and
         len(files) == len(old_pins) and {f.get("path") for f in files} == set(old_pins)
         and set(old_pins) == set(implementation_pins()), "COMPLETE_ORIGINAL_IMPLEMENTATION_RETENTION")
    for item in files:
        raw = member(root, item["retained_path"], item["sha256"])
        need(item["sha256"] == old_pins[item["path"]] and item.get("bytes") == len(raw),
             "ORIGINAL_IMPLEMENTATION_BYTES_CHANGED")
    for key in ("design", "design_file_sha256", "global_ledger", "global_budget_audit",
                "global_budget_audit_sha256", "global_budget_audit_path"):
        need(document.get(key) == original.get(key), "W1R_CANNOT_CHANGE_SOURCE_DESIGN_OR_BUDGET")
    configuration = json_member(root, recovery["source_configuration"])
    need(configuration.get("schema") == "kws-w1-source-controller-config-v1"
         and configuration.get("protocol") == recovery["source_protocol"]
         and configuration.get("source_exclusions") == original["design"]["source_exclusions"]
         and configuration["design"]["sha256"] == original["design_file_sha256"]
         and json_member(root, configuration["design"]) == original["design"], "ORIGINAL_SOURCE_CONFIGURATION_BINDING")
    source_corpus = json_member(root, recovery["source_custody_input"])
    incomplete = json_member(root, recovery["incomplete_corpus"])
    need(source_corpus.get("schema") == CORPUS_SCHEMA
         and incomplete.get("schema") == "kws-weak-intent-corpus-outcomes-v1",
         "ORIGINAL_SOURCE_OUTCOME_SCHEMAS")
    for corpus in (source_corpus, incomplete):
        need(corpus.get("protocol_sha256") == source_sha
             and corpus.get("configuration_sha256") == recovery["source_configuration"]["sha256"]
             and corpus.get("source_evidence_status") == "UNKNOWN" and corpus.get("human_gold") is False
             and corpus.get("promotion_allowed") is False, "ORIGINAL_SOURCE_CORPUS_BINDING")
    rows = source_corpus.get("rows")
    need(type(rows) is list and len(rows) == 144 and rows == incomplete.get("rows")
         and digest(canonical(rows)) == recovery.get("original_rows_sha256"), "ALL_144_ORIGINAL_ROWS_ORDERED_EQUAL")
    terminal = json_member(root, recovery["failed_terminal"])
    need(terminal.get("schema") == "kws-w1-source-batch-terminal-v1"
         and terminal.get("status") == "FAILED_NO_RETRY" and terminal.get("fit_allowed") is False
         and terminal.get("source_custody_verified") is False
         and terminal.get("configuration_sha256") == recovery["source_configuration"]["sha256"]
         and terminal.get("corpus") == recovery["incomplete_corpus"]
         and terminal.get("failure", {}).get("phase") == "source_custody_validation"
         and terminal.get("custody_process", {}).get("returncode") == 1
         and terminal.get("custody_process", {}).get("verification_model_calls") == 0,
         "ORIGINAL_FAILED_CUSTODY_MUST_BE_PRESERVED")
    expected_counts = {"planned_logical_utterances": 144, "logical_starts": 144, "logical_returned": 144,
                       "logical_failed": 0, "logical_not_dispatched": 0, "logical_unknown_consumed": 0,
                       "component_starts": 288, "component_start_files": 288, "component_returns": 288,
                       "component_declared_returns": 288, "component_unknown_consumed": 0,
                       "model_initializations_budget_charged": 75, "model_initializations_returned": 75,
                       "model_initializations_unknown_consumed": 0,
                       "initialization_groups_started": 74, "initialization_groups_returned": 74}
    need(terminal.get("counts") == expected_counts, "NO_SOURCE_RETRY_OR_INCOMPLETE_GENERATION_RECOVERY")
    stderr = member(root, recovery["custody_stderr"]["path"], recovery["custody_stderr"]["sha256"])
    need(stderr.rstrip().endswith(b"ValueError: BOUNDED_REAL_WAVEFORM"), "ONLY_SHORT_INPUT_CUSTODY_FAILURE_RECOVERABLE")
    short = [{"row_id": r["row_id"], "pcm_samples": r["pcm_samples"]}
             for r in rows if type(r.get("pcm_samples")) is int and r["pcm_samples"] < 6400]
    need(short and all(832 <= r["pcm_samples"] < 6400 for r in short)
         and recovery.get("short_input_rows") == short, "EXACT_UNMODIFIED_SHORT_INPUT_ROSTER")
    audit = recovery.get("pre_fit_zero_audit")
    need(type(audit) is dict and audit == {
        "schema": "kws-w1r-pre-fit-budget-snapshot-v2", "global_ledger": original["global_ledger"],
        "global_budget_audit_sha256": original["global_budget_audit_sha256"],
        "historical_target_fits": 0, "historical_target_updates": 0,
        "fit_record_inventory": [], "target_fits_before_recovery": 0, "reserved_updates_before_recovery": 0,
        "recovery_model_calls": 0, "source_regeneration_calls": 0}, "EXPLICIT_ZERO_FIT_RECOVERY_SNAPSHOT")
    need(original["global_budget_audit"]["historical_target_fits"] == 0
         and original["global_budget_audit"]["historical_target_updates"] == 0,
         "W1R_MUST_PRECEDE_ANY_TARGET_FIT")
    return rows


def validate_protocol(document, root):
    spec = RECOVERY_SPEC if is_recovery(document) else SPEC
    need(document.get("schema") in (SCHEMA, RECOVERY_SCHEMA)
         and all(document.get(k) == v for k, v in spec.items()), "FROZEN_W1_SPEC_CHANGED")
    validate_procedural_seeds(document)
    need(document.get("implementation_sha256") == implementation_pins(), "W1_IMPLEMENTATION_CHANGED_AFTER_FREEZE")
    need(type(document.get("global_ledger")) is str and Path(document["global_ledger"]).is_absolute(), "GLOBAL_LEDGER_REQUIRED")
    validate_budget_audit(document["global_budget_audit"], root, document["global_ledger"])
    need(is_digest(document.get("global_budget_audit_sha256")), "GLOBAL_BUDGET_AUDIT_PIN")
    need(pinned(document["global_budget_audit_path"], document["global_budget_audit_sha256"]) ==
         document["global_budget_audit"], "ORIGINAL_GLOBAL_BUDGET_AUDIT_CHANGED")
    if is_recovery(document):
        validate_recovery_binding(document, root)
    return validate_design(document["design"], root)


def freeze_recovery(request_path, request_sha, root, output, corpus_output):
    """Zero-model, both-role custody recovery; write new files, never old outcomes."""
    request = pinned(request_path, request_sha)
    need(request.get("schema") == "kws-weak-intent-recovery-request-v2"
         and set(request) == {"schema", *RECOVERY_REFS}, "EXPLICIT_RECOVERY_REQUEST")
    original = json_member(root, request["source_protocol"])
    source_corpus = json_member(root, request["source_custody_input"])
    ledger = Path(original["global_ledger"])
    need(ledger.is_dir() and not ledger.is_symlink(), "ORIGINAL_GLOBAL_LEDGER_REQUIRED")
    output, corpus_output = Path(output), Path(corpus_output)
    need(output.resolve() != corpus_output.resolve() and not output.exists() and not corpus_output.exists(),
         "NEW_RECOVERY_OUTPUT_PATHS_REQUIRED")
    # The same allocation lock used by fits also makes the zero-fit snapshot
    # contemporaneous with this freeze, rather than an unchecked declaration.
    lock = ledger / ".allocation-lock"
    lock.mkdir()
    try:
        need(not list(ledger.glob("fit-*.json")) and not list(ledger.glob("holdout-*.json")),
             "W1R_MUST_PRECEDE_ANY_TARGET_FIT")
        audit = validate_budget_audit(original["global_budget_audit"], root, ledger)
        need(audit["historical_target_fits"] == audit["historical_target_updates"] == 0,
             "W1R_MUST_PRECEDE_ANY_TARGET_FIT")
        recovery = {"schema": "kws-w1-short-input-recovery-binding-v2",
            **{k: request[k] for k in RECOVERY_REFS},
            "source_protocol_sha256": request["source_protocol"]["sha256"],
            "original_status": "FAILED_NO_RETRY",
            "original_rows_sha256": digest(canonical(source_corpus["rows"])),
            "short_input_rows": [{"row_id": r["row_id"], "pcm_samples": r["pcm_samples"]}
                                 for r in source_corpus["rows"] if r["pcm_samples"] < 6400],
            "pre_fit_zero_audit": {"schema": "kws-w1r-pre-fit-budget-snapshot-v2",
                "global_ledger": str(ledger), "global_budget_audit_sha256": original["global_budget_audit_sha256"],
                "historical_target_fits": audit["historical_target_fits"],
                "historical_target_updates": audit["historical_target_updates"],
                "fit_record_inventory": [], "target_fits_before_recovery": 0,
                "reserved_updates_before_recovery": 0, "recovery_model_calls": 0, "source_regeneration_calls": 0}}
        protocol = {**original, "schema": RECOVERY_SCHEMA, **RECOVERY_SPEC,
                    "recovery": recovery, "implementation_sha256": implementation_pins()}
        protocol_sha = digest(canonical(protocol) + b"\n")
        corpus = {**source_corpus, "schema": RECOVERY_CORPUS_SCHEMA, "protocol_sha256": protocol_sha,
                  "source_protocol_sha256": recovery["source_protocol_sha256"], "recovery": recovery}
        # Only this independent recovery stage opens both roles. Training's
        # metadata validator below never opens HOLDOUT audio/native tensors.
        for role in ("train", "holdout"):
            validate_corpus(corpus, protocol, protocol_sha, root, role)
        write_once(output, protocol)
        need(file_sha(output) == protocol_sha, "ACTUAL_RECOVERY_PROTOCOL_FILE_IDENTITY")
        write_once(corpus_output, corpus)
        return {"protocol_sha256": protocol_sha, "corpus_sha256": file_sha(corpus_output),
                "original_status": "FAILED_NO_RETRY", "verified_original_rows": 144,
                "recovery_model_calls": 0, "source_regeneration_calls": 0, "target_fits": 0}
    finally:
        lock.rmdir()


def supervision_role(row, candidate):
    need(candidate in CANDIDATES, "CANDIDATE")
    need(row.get("evidence_status") == {c: "UNKNOWN" for c in CANDIDATES}, "SPEECH_EVIDENCE_MUST_REMAIN_UNKNOWN")
    return "weak_positive_intent" if row["condition_id"] == candidate else "unlabeled_speech"


def procedural_pcm(seed, np):
    """Known program non-speech only; never draw from a speech corpus."""
    need(type(seed) is int and seed >= 0, "PROCEDURAL_NOISE_SEED")
    rng = np.random.default_rng(seed)
    count = SPEC["procedural_nonspeech"]["duration_samples"]
    mode = seed % 3
    values = (rng.normal(0.0, .03, count) if mode == 0 else
              rng.uniform(-.04, .04, count) if mode == 1 else np.zeros(count))
    return np.rint(np.clip(values, -.98, .98) * 32768).astype("<i2").tobytes()


def wav_pcm(raw):
    """Original W1 reader: its 6400-sample gate is deliberately unchanged."""
    return _wav_pcm(raw, 6400)


def recovery_wav_pcm(raw):
    """W1R only: 512 + 2*160 samples yield three complete frontend frames."""
    return _wav_pcm(raw, 832)


def _wav_pcm(raw, minimum_samples):
    with wave.open(io.BytesIO(raw), "rb") as stream:
        need(stream.getnchannels() == 1 and stream.getsampwidth() == 2
             and stream.getframerate() == 16000 and stream.getcomptype() == "NONE", "PCM16_MONO_16K_REQUIRED")
        count = stream.getnframes()
        need(minimum_samples <= count <= 256000, "BOUNDED_REAL_WAVEFORM")
        pcm = stream.readframes(count)
    need(len(pcm) == 2 * count, "COMPLETE_WAV_DATA")
    return pcm


def validate_generation(root, row, planned, source, runtime, protocol_sha, ancestry_audit_sha,
                        input_contract=SCHEMA):
    """Verify original two-session artifacts, not a caller's verified flag.

    The explicit native receipt contract is shared with the prospective source
    controller. Its hashes bind real input IDs, speaker ID, mel and vocoder
    float outputs to the returned 16 kHz waveform.
    """
    need(input_contract in (SCHEMA, RECOVERY_SCHEMA), "EXPLICIT_NATIVE_INPUT_CONTRACT")
    reader = recovery_wav_pcm if input_contract == RECOVERY_SCHEMA else wav_pcm
    import numpy as np
    receipt = json_member(root, row["generation"])
    folder = PurePosixPath(row["generation"]["path"]).parent

    def local(name, expected=None):
        need(type(name) is str and PurePosixPath(name).name == name, "ATTEMPT_LOCAL_FILENAME")
        return member(root, (folder / name).as_posix(), expected)

    def document(name, expected=None):
        return json.loads(local(name, expected), object_pairs_hook=_unique,
                          parse_constant=lambda _: need(False, "NONFINITE_JSON"))

    def array_file(name, expected, shape, dtype):
        raw = local(name, expected)
        array = np.load(io.BytesIO(raw), allow_pickle=False)
        need(isinstance(array, np.ndarray) and list(array.shape) == shape and str(array.dtype) == dtype
             and array.size > 0 and array.dtype.kind in "fiu" and np.isfinite(array).all(), "ACTUAL_NATIVE_ARRAY")
        return array

    need(receipt.get("schema") == "kws-native-tts-returned-v1" and receipt.get("state") == "RETURNED"
         and receipt.get("request_id") == row["row_id"] and receipt.get("logical_tts_attempts") == 1
         and receipt.get("component_attempts") == 2 and receipt.get("component_returns") == 2
         and receipt.get("retry_count") == 0 and receipt.get("observed_evidence_status") == "UNKNOWN",
         "REAL_NATIVE_RETURN_REQUIRED")
    request = document("request.json", receipt["request_sha256"])
    started = document("started.json", receipt["started_sha256"])
    details = receipt["details"]
    acoustic = document("acoustic-first-return.json", details["acoustic_first_return_sha256"])
    vocoder = document("vocoder-first-return.json", details["vocoder_first_return_sha256"])
    expected = {"request_id": row["row_id"], "source_id": source["source_id"], "role": source["role"],
                "ancestor_ids": source["ancestor_ids"], "condition_id": planned["condition_id"],
                "intent": planned["generation_intent"], "seed": planned["seed"],
                "protocol_sha256": protocol_sha, "ancestry_audit_sha256": ancestry_audit_sha}
    need(all(request.get(k) == v for k, v in expected.items()), "NATIVE_REQUEST_DIFFERS_FROM_FROZEN_DESIGN")
    native_request = request["native"]
    if "native" in planned:
        need(native_request == planned["native"], "NATIVE_PROGRAM_DIFFERS_FROM_FROZEN_DESIGN")
    need(native_request.get("native_input_ids") == planned["native_input_ids"]
         and native_request.get("native_sid") == source["native_sid"]
         and native_request.get("engine_family") == source["engine_family"]
         and native_request.get("source_parent") == "vctk-speaker:" + source["speaker_key"].removeprefix("VCTK_")
         and native_request.get("speakers_sha256") == source["speaker_map"]["sha256"],
         "NATIVE_REQUEST_SOURCE_OR_IDS")
    need(request.get("source_assets") == {k: v for k, v in runtime.items() if k != "engine_family"},
         "REQUEST_ASSETS_DIFFER_FROM_PREREGISTERED_RUNTIME")
    need(started.get("schema") == "kws-native-tts-started-v1"
         and started.get("request_sha256") == receipt["request_sha256"]
         and started.get("logical_tts_attempt") == 1 and started.get("retry_allowed") is False,
         "ACTUAL_NO_RETRY_START_REQUIRED")
    arrays, actual_inputs = {}, {}
    for ordinal, (name, stage) in enumerate((("acoustic", acoustic), ("vocoder", vocoder)), 1):
        meta = stage["native_metadata"]
        component = document(name + "-started.json", meta["component_started_sha256"])
        need(meta.get("request_sha256") == receipt["request_sha256"]
             and component.get("request_sha256") == receipt["request_sha256"]
             and component.get("component") == name and component.get("ordinal") == ordinal,
             "ACTUAL_COMPONENT_START_BINDING")
        need(meta.get("model_sha256") == runtime[name + "_model"]["sha256"]
             and meta.get("runner_sha256") == runtime["runner"]["sha256"], "PINNED_ACTUAL_NATIVE_MODEL_AND_PROGRAM")
        array = array_file(stage["file"], stage["file_sha256"], stage["shape"], stage["dtype"])
        payload = array.tobytes(order="C")
        need(array.dtype.kind == "f" and len(payload) == stage["tensor_bytes"]
             and digest(payload) == stage["tensor_sha256"], "FIRST_RETURN_NATIVE_PAYLOAD")
        arrays[name] = array
        records = meta.get("actual_input_files")
        need(type(records) is dict and records and component.get("actual_inputs") == records,
             "ORIGINAL_ACTUAL_INPUT_FILES_REQUIRED")
        actual_inputs[name] = {key: array_file(ref["file"], ref["sha256"], ref["shape"], ref["dtype"])
                               for key, ref in records.items()}
    acoustic_inputs = actual_inputs["acoustic"]
    need("input_ids" in acoustic_inputs and "speaker_id" in acoustic_inputs, "ACTUAL_IDS_AND_SPEAKER_TENSORS_REQUIRED")
    ids, sid = acoustic_inputs["input_ids"], acoustic_inputs["speaker_id"]
    need(ids.dtype.kind in "iu" and ids.reshape(-1).tolist() == planned["native_input_ids"]
         and sid.dtype.kind in "iu" and sid.size == 1 and int(sid.reshape(-1)[0]) == source["native_sid"],
         "ACTUAL_NATIVE_ID_OR_SPEAKER_MISMATCH")
    need(list(ids.shape) == native_request.get("input_shape") and str(ids.dtype) == native_request.get("input_dtype"),
         "ACTUAL_NATIVE_INPUT_GEOMETRY")
    for stage in (acoustic, vocoder):
        meta = stage["native_metadata"]
        need(meta.get("native_input_ids") == planned["native_input_ids"] and meta.get("native_sid") == source["native_sid"],
             "NATIVE_METADATA_INPUT_IDENTITY")
    vmeta = vocoder["native_metadata"]
    need("mel" in actual_inputs["vocoder"], "ACTUAL_VOCODER_FEED_REQUIRED")
    mel = actual_inputs["vocoder"]["mel"]
    transform = vmeta.get("mel_transform")
    if transform == {"kind": "identity"}:
        expected_mel = arrays["acoustic"]
    else:
        need(type(transform) is dict and set(transform) == {"kind", "axes"} and transform["kind"] == "transpose"
             and sorted(transform["axes"]) == list(range(arrays["acoustic"].ndim)), "EXPLICIT_MEL_TRANSFORM_REQUIRED")
        expected_mel = arrays["acoustic"].transpose(transform["axes"])
    need(mel.shape == expected_mel.shape and np.array_equal(mel, expected_mel)
         and vmeta.get("acoustic_tensor_sha256") == acoustic["tensor_sha256"]
         and vmeta.get("input_mel_tensor_sha256") == digest(mel.tobytes(order="C")), "ACTUAL_VOCODER_MEL_HANDOFF")
    need(type(details.get("native_sample_rate")) is int and 8000 <= details["native_sample_rate"] <= 96000
         and details.get("canonical_sample_rate") == 16000, "ACTUAL_NATIVE_AND_CANONICAL_RATES")
    need(arrays["vocoder"].size <= 8 * details["native_sample_rate"], "ORIGINAL_NATIVE_PHYSICAL_DURATION_CAP")
    need((folder / details["wav_file"]).as_posix() == row["wav"]["path"]
         and details.get("wav_sha256") == row["wav"]["sha256"]
         and details.get("pcm_sha256") == row["pcm_sha256"]
         and details.get("pcm_samples") == row["pcm_samples"], "NATIVE_RETURN_WAV_BINDING")
    conversion = details.get("conversion")
    need(type(conversion) is dict and conversion.get("input_tensor_sha256") == vocoder["tensor_sha256"]
         and conversion.get("output_wav_sha256") == row["wav"]["sha256"]
         and conversion.get("source_sample_rate") == details["native_sample_rate"]
         and conversion.get("target_sample_rate") == 16000
         and is_digest(conversion.get("program_sha256")), "ACTUAL_CONVERSION_CHAIN")
    import scipy
    from scipy.signal import resample_poly
    need(conversion.get("scipy_version") == scipy.__version__, "PINNED_RESAMPLER_VERSION")
    assets = [runtime[k] for k in ("acoustic_model", "vocoder_model", "runner")] + runtime.get("assets", [])
    need(conversion["program_sha256"] in {a["sha256"] for a in assets}, "PINNED_CONVERSION_PROGRAM")
    rate = details["native_sample_rate"]
    divisor = math.gcd(rate, 16000)
    samples = resample_poly(arrays["vocoder"].astype(np.float64).reshape(-1),
                            16000 // divisor, rate // divisor, window=("kaiser", 5.0),
                            padtype="constant", cval=0.0)
    recomputed = np.rint(np.clip(samples, -1.0, 32767.0 / 32768) * 32768).astype("<i2").tobytes()
    supplied = reader(member(root, row["wav"]["path"], row["wav"]["sha256"], 1024 * 1024))
    need(recomputed == supplied, "CANONICAL_PCM_NOT_REPRODUCIBLE_FROM_NATIVE_RETURN")
    return receipt


def validate_corpus(document, protocol, protocol_sha, root, role):
    source_map, planned = validate_protocol(protocol, root)
    need(role in ("train", "holdout"), "ONE_EXPLICIT_AUDIO_ROLE")
    recovered = is_recovery(protocol)
    schema = RECOVERY_CORPUS_SCHEMA if recovered else CORPUS_SCHEMA
    source_sha = protocol["recovery"]["source_protocol_sha256"] if recovered else protocol_sha
    reader = recovery_wav_pcm if recovered else wav_pcm
    need(document.get("schema") == schema and document.get("protocol_sha256") == protocol_sha,
         "CORPUS_PROTOCOL_BINDING")
    if recovered:
        original = json_member(root, protocol["recovery"]["source_custody_input"])
        need(document == {**original, "schema": RECOVERY_CORPUS_SCHEMA, "protocol_sha256": protocol_sha,
                          "source_protocol_sha256": source_sha, "recovery": protocol["recovery"]},
             "W1R_CORPUS_MUST_PRESERVE_ORIGINAL_ORDERED_ROWS_AND_METADATA")
    rows = document.get("rows")
    need(type(rows) is list and len(rows) == len(planned) and
         len({r.get("row_id") for r in rows}) == len(planned)
         and {r.get("row_id") for r in rows} == set(planned), "COMPLETE_PLANNED_CORPUS")
    need(all(r.get("outcome") == "returned" for r in rows), "COMPLETE_RETURNED_144_COHORT_BEFORE_ANY_FIT_OR_READOUT")
    selected, pcms, all_pcm_ids = [], {}, set()
    for row in rows:
        design_row = planned[row["row_id"]]
        source = source_map[design_row["source_id"]]
        for key in ("source_id", "role", "engine_family", "ancestor_ids"):
            need(row.get(key) == source[key], "ROW_LINEAGE_OR_ROLE_CHANGED")
        for key in ("condition_id", "generation_intent"):
            need(row.get(key) == design_row[key], "ROW_INTENT_CHANGED")
        need(row.get("evidence_status") == {c: "UNKNOWN" for c in CANDIDATES}, "NO_SPEECH_EVIDENCE_UPGRADE")
        need(row.get("outcome") in ("returned", "failed"), "OUTCOME_REQUIRED")
        if row["outcome"] == "returned":
            need(is_digest(row.get("pcm_sha256")) and row["pcm_sha256"] not in all_pcm_ids,
                 "REUSED_OR_UNBOUND_CORPUS_PCM")
            all_pcm_ids.add(row["pcm_sha256"])
        if row["role"] != role:
            continue  # Never open held-out waveform/tensors during training.
        need(row["outcome"] == "returned", "INCOMPLETE_W1_ROLE_NO_AUTOMATIC_REPLACEMENT")
        runtime = next(r for r in protocol["design"]["runtimes"] if r["engine_family"] == source["engine_family"])
        validate_generation(root, row, design_row, source, runtime, source_sha,
                            protocol["design"]["source_exclusions"]["sha256"],
                            input_contract=RECOVERY_SCHEMA if recovered else SCHEMA)
        pcm = reader(member(root, row["wav"]["path"], row["wav"]["sha256"], 1024 * 1024))
        need(type(row.get("pcm_samples")) is int and len(pcm) == 2 * row["pcm_samples"]
             and digest(pcm) == row["pcm_sha256"], "ACTUAL_PCM_IDENTITY")
        selected.append(row)
        pcms[row["row_id"]] = pcm
    need(len(selected) == (96 if role == "train" else 48), "COMPLETE_SELECTED_ROLE")
    return selected, pcms


def reserve_fit(protocol, protocol_sha, corpus_sha, candidate, output):
    need(candidate in CANDIDATES, "CANDIDATE")
    ledger = Path(protocol["global_ledger"])
    ledger.mkdir(parents=True, exist_ok=True, mode=0o700)
    need(not ledger.is_symlink(), "GLOBAL_LEDGER_SYMLINK")
    lock = ledger / ".allocation-lock"
    lock.mkdir()
    try:
        records = [read_json(p) for p in ledger.glob("fit-*.json") if p.is_file()]
        for old in records:
            need(type(old.get("updates_reserved")) is int and old["updates_reserved"] > 0, "UNACCOUNTED_GLOBAL_FIT")
        # W1R replaces an unstarted W1 training contract; it is not another
        # allowance. Both identities share the original two-fit ceiling.
        same = [r for r in records if r.get("arm") in (ARM, RECOVERY_ARM)]
        arm = protocol.get("arm", ARM)
        need(arm in (ARM, RECOVERY_ARM), "EXPLICIT_WEAK_STUDY_ARM")
        audit = protocol["global_budget_audit"]
        prior_fits = audit["historical_target_fits"] + len(records)
        prior_updates = audit["historical_target_updates"] + sum(r["updates_reserved"] for r in records)
        need(prior_fits < SPEC["global_max_fits"] and
             prior_updates + 2048 <= SPEC["global_max_updates"], "GLOBAL_FIT_BUDGET_EXHAUSTED")
        need(len(same) < 2 and sum(r["updates_reserved"] for r in same) + 2048 <= 4096, "W1_FIT_BUDGET_EXHAUSTED")
        need(not any(r.get("candidate") == candidate for r in same), "W1_FIT_ALREADY_STARTED_NO_RETRY")
        need(all(r.get("training_protocol_sha256") == protocol_sha and r.get("corpus_sha256") == corpus_sha for r in same),
             "W1_PROSPECTIVE_PROTOCOL_OR_CORPUS_CHANGED")
        record = {"arm": arm, "candidate": candidate, "seed": SEEDS[candidate], "seed_index": 0,
                  "training_protocol_sha256": protocol_sha, "corpus_sha256": corpus_sha,
                  "updates_reserved": 2048, "output": str(Path(output).resolve()),
                  "global_budget_audit_sha256": protocol["global_budget_audit_sha256"],
                  "previous_global_fits": prior_fits, "previous_global_reserved_updates": prior_updates,
                  **recovery_identity(protocol)}
        path = ledger / ("fit-" + digest(canonical(record)) + ".json")
        write_once(path, record)
        return record, str(path), file_sha(path)
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze")
    for name in ("design", "root", "ledger", "budget-audit", "output"):
        freeze_parser.add_argument("--" + name, type=Path, required=True)
    freeze_parser.add_argument("--budget-audit-sha256", required=True)
    recovery_parser = sub.add_parser("freeze-recovery")
    for name in ("request", "root", "output", "corpus-output"):
        recovery_parser.add_argument("--" + name, type=Path, required=True)
    recovery_parser.add_argument("--request-sha256", required=True)
    args = parser.parse_args()
    if args.command == "freeze-recovery":
        print(json.dumps(freeze_recovery(args.request, args.request_sha256, args.root,
                                        args.output, args.corpus_output), sort_keys=True))
    else:
        print("protocol_sha256=" + freeze(args.design, args.root, args.ledger,
                                         args.budget_audit, args.budget_audit_sha256, args.output))


if __name__ == "__main__":
    main()
