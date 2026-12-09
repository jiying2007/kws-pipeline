"""Build candidate-specific TRAIN/DEV snapshots after recomputing E1-B admission."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (CANDIDATES, CONDITIONS, canonical, digest, is_digest, member, need,
                    object_hash, read_json, verify_lineage, write_once)
from source_evidence import evaluate_corpus, pcm_from_wav, qualify

ARMS = {"L1": (8, 1, 96), "L2": (8, 4, 384), "L3": (8, 16, 1536), "L4": (16, 2, 384)}


def validate_design(rows, arm):
    need(arm in ARMS, "REGISTERED_LEARNING_ARM")
    components = verify_lineage(rows)
    for role, (sources, repeats, count) in (("train", ARMS[arm]), ("development", (4, 4, 192))):
        selected = [r for r in rows if r["role"] == role]
        need(all(len({r["engine_family"] for r in selected if r["source_id"] == source}) == 1
                 for source in {r["source_id"] for r in selected}), "FIXED_ENGINE_PER_SOURCE")
        need(len(selected) == count and len({r["source_id"] for r in selected}) == sources,
             "FIXED_PLANNED_ROLE_DENOMINATOR")
        need(len({components[r["row_id"]] for r in selected}) == sources, "INDEPENDENT_VOICE_ANCESTRY_COMPONENTS")
        need(len({r["engine_family"] for r in selected}) >= 2, "TWO_ENGINE_FAMILIES")
        by_engine = Counter({source: next(r["engine_family"] for r in selected if r["source_id"] == source)
                             for source in {r["source_id"] for r in selected}}.values())
        need(max(by_engine.values()) - min(by_engine.values()) <= 1, "BALANCED_ENGINE_SOURCE_COUNTS")
        cells = Counter((r["source_id"], r["condition_id"]) for r in selected)
        need(len(cells) == sources * len(CONDITIONS) and set(cells.values()) == {repeats},
             "CROSSED_SOURCE_CONDITION_REPEATS")
    need(set(r["role"] for r in rows) == {"train", "development"}, "TRAIN_DEV_ONLY")


def validate_learning_design(corpus):
    rows = {r["row_id"]: r for r in corpus["rows"]}
    need(len(rows) == len(corpus["rows"]) and set(corpus.get("arms", {})) == set(ARMS), "ALL_FOUR_LEARNING_ARMS")
    selected = {}
    for arm, keys in corpus["arms"].items():
        need(isinstance(keys, list) and len(keys) == len(set(keys)) and set(keys) <= set(rows), "UNIQUE_ARM_ROWS")
        selected[arm] = [rows[k] for k in keys]
        validate_design(selected[arm], arm)
    dev = [{r["row_id"] for r in selected[a] if r["role"] == "development"} for a in ARMS]
    need(all(d == dev[0] for d in dev), "IDENTICAL_DEV_ACROSS_ARMS")
    train = {a: {r["row_id"] for r in selected[a] if r["role"] == "train"} for a in ARMS}
    need(train["L1"] < train["L2"] < train["L3"], "NESTED_GENERATION_VOLUME_ARMS")
    families = [{r["source_id"] for r in selected[a] if r["role"] == "train"} for a in ("L1", "L2", "L3")]
    need(families[0] == families[1] == families[2], "FIXED_VOICE_ROOTS_FOR_VOLUME_CURVE")
    return selected


def validate_admitted(rows, results, candidate):
    admitted = [r for r in rows if results[r["row_id"]].get("decision") == r["condition_id"]
                and results[r["row_id"]]["evidence_status"][candidate] != "UNKNOWN"]
    for role in ("train", "development"):
        for source in {r["source_id"] for r in rows if r["role"] == role}:
            group = [r for r in admitted if r["role"] == role and r["source_id"] == source]
            positive = [r for r in group if results[r["row_id"]]["evidence_status"][candidate] == "SUPPORTED_TARGET"]
            negative = [r for r in group if results[r["row_id"]]["evidence_status"][candidate] == "SUPPORTED_NON_TARGET"]
            need(positive and len({r["condition_id"] for r in negative}) == 11,
                 "EACH_SOURCE_NEEDS_TARGET_AND_ALL_NEGATIVE_CONDITIONS")
    need(not any(r["condition_id"] != candidate and results[r["row_id"]]["evidence_status"][candidate] == "SUPPORTED_TARGET"
                 for r in rows), "SOURCE_TARGET_CONFLICT")
    return admitted


def build_snapshot(root, corpus, rules, confirmation_root, confirmation, candidate, arm, output, release_output):
    need(candidate in CANDIDATES, "CANDIDATE")
    # Recompute the full confirmation; never trust a caller's passed=true document.
    qualification, _ = qualify(confirmation_root, confirmation, rules)
    need(qualification["passed"], "E1B_SOURCE_CONFIRMATION_NOT_PASSED")
    need(corpus.get("schema") == "kws-exploration-corpus-v1"
         and corpus.get("evidence_rule_sha256") == object_hash(rules), "CORPUS_IDENTITY")
    verify_lineage(confirmation["rows"] + corpus["rows"])
    rows = validate_learning_design(corpus)[arm]
    confirmed_families = {r["engine_family"] for r in confirmation["rows"]}
    need({r["engine_family"] for r in rows} == confirmed_families, "TRAIN_DEV_ENGINES_NOT_SOURCE_QUALIFIED")
    # Metadata for sealed roles may be inspected for ancestry; no sealed PCM is opened.
    subset = {**corpus, "rows": rows}
    results = evaluate_corpus(root, subset, rules)
    admitted = validate_admitted(rows, results, candidate)
    output = Path(output)
    release_output = Path(release_output)
    need(not release_output.resolve().is_relative_to(output.resolve()), "RELEASE_MUST_BE_OUTSIDE_SNAPSHOT")
    output.mkdir(parents=False, exist_ok=False, mode=0o700)
    (output / "pcm").mkdir()
    manifest_rows = []
    files = []
    for index, row in enumerate(admitted):
        pcm = pcm_from_wav(member(root, row["wav_path"], row["wav_sha256"], 1024 * 1024))
        path = "pcm/%06d.pcm" % index
        (output / path).write_bytes(pcm)
        files.append({"path": path, "sha256": digest(pcm), "bytes": len(pcm)})
        manifest_rows.append({k: row[k] for k in ("row_id", "role", "source_id", "ancestor_ids", "engine_family", "condition_id")}
                             | {"pcm_path": path, "pcm_sha256": digest(pcm), "pcm_samples": len(pcm) // 2,
                                "label": int(results[row["row_id"]]["evidence_status"][candidate] == "SUPPORTED_TARGET"),
                                "evidence_status": results[row["row_id"]]["evidence_status"][candidate],
                                "evidence_sha256": object_hash(results[row["row_id"]])})
    manifest = {"schema": "kws-exploration-training-snapshot-v1", "candidate": candidate, "arm": arm,
                "source_qualification_id": qualification["qualification_id"],
                "evidence_rule_sha256": object_hash(rules), "source_corpus_sha256": object_hash(corpus),
                "planned_rows": len(rows), "unknown_rows": len(rows) - len(admitted), "rows": manifest_rows,
                "files": files, "promotion_allowed": False, "label_kind": "machine-silver",
                "calibration_pcm_opened": False, "locked_test_pcm_opened": False}
    write_once(output / "MANIFEST.json", manifest)
    write_once(output / "QUALIFICATION.json", qualification)
    write_once(output / "SNAPSHOT.json", {"schema": "kws-exploration-snapshot-seal-v1",
               "manifest_sha256": digest((output / "MANIFEST.json").read_bytes()),
               "qualification_sha256": digest((output / "QUALIFICATION.json").read_bytes())})
    metadata = [{k: r[k] for k in ("row_id", "role", "source_id", "ancestor_ids", "engine_family", "condition_id")}
                for r in corpus["rows"]]
    release = {"schema": "kws-exploration-training-release-v1", "candidate": candidate, "arm": arm,
               "study_id": corpus["study_id"], "qualification": qualification,
               "snapshot_sha256": digest((output / "SNAPSHOT.json").read_bytes()),
               "evidence_rule_sha256": object_hash(rules), "source_corpus_sha256": object_hash(corpus),
               "learning_design": {"rows": metadata, "arms": corpus["arms"]}, "evidence": results,
               "promotion_allowed": False}
    write_once(release_output, release)
    return manifest


def verify_snapshot(root, candidate=None, *, release_path=None, release_sha256=None):
    need(release_path is not None and is_digest(release_sha256), "EXTERNAL_FROZEN_TRAINING_RELEASE_PIN_REQUIRED")
    release_raw = Path(release_path).read_bytes()
    need(digest(release_raw) == release_sha256, "EXTERNAL_TRAINING_RELEASE_CHANGED")
    release = read_json(release_path)
    need(release.get("schema") == "kws-exploration-training-release-v1" and release.get("promotion_allowed") is False,
         "TRAINING_RELEASE_SCOPE")
    root = Path(root)
    need(root.is_dir() and not root.is_symlink(), "REGULAR_SNAPSHOT")
    seal = read_json(root / "SNAPSHOT.json")
    need(digest((root / "SNAPSHOT.json").read_bytes()) == release.get("snapshot_sha256"), "SNAPSHOT_DIFFERS_FROM_RELEASE")
    need(seal.get("schema") == "kws-exploration-snapshot-seal-v1", "SNAPSHOT_SEAL")
    manifest = __import__("json").loads(member(root, "MANIFEST.json", seal["manifest_sha256"]))
    qualification = __import__("json").loads(member(root, "QUALIFICATION.json", seal["qualification_sha256"]))
    need(qualification.get("schema") == "kws-exploration-source-qualification-v1"
         and qualification.get("passed") is True and qualification.get("promotion_allowed") is False
         and qualification == release.get("qualification")
         and qualification.get("evidence_rule_sha256") == release.get("evidence_rule_sha256"),
         "QUALIFIED_SYNTHETIC_SOURCE")
    identity = dict(qualification)
    identity.pop("qualification_id", None)
    need(object_hash(identity) == qualification["qualification_id"] == manifest.get("source_qualification_id"),
         "SOURCE_QUALIFICATION_IDENTITY")
    need(manifest.get("schema") == "kws-exploration-training-snapshot-v1"
         and manifest.get("candidate") in CANDIDATES and (candidate is None or manifest["candidate"] == candidate)
         and manifest.get("promotion_allowed") is False and manifest.get("label_kind") == "machine-silver"
         and manifest.get("calibration_pcm_opened") is False and manifest.get("locked_test_pcm_opened") is False,
         "TRAINING_SNAPSHOT_SCOPE")
    rows = manifest["rows"]
    need(manifest["candidate"] == release["candidate"] and manifest["arm"] == release["arm"]
         and manifest["source_corpus_sha256"] == release["source_corpus_sha256"]
         and manifest["evidence_rule_sha256"] == release["evidence_rule_sha256"], "RELEASE_MANIFEST_IDENTITIES")
    planned = validate_learning_design(release["learning_design"])[manifest["arm"]]
    admitted = validate_admitted(planned, release["evidence"], manifest["candidate"])
    need({r["row_id"] for r in admitted} == {r["row_id"] for r in rows}, "ADMITTED_ROWS_DIFFER_FROM_RELEASE")
    metadata = {r["row_id"]: r for r in admitted}
    verify_lineage(rows)
    need(set(r["role"] for r in rows) == {"train", "development"}, "NO_SEALED_AUDIO")
    need(manifest["arm"] in ARMS and manifest["planned_rows"] == ARMS[manifest["arm"]][2] + 192
         and manifest["unknown_rows"] == manifest["planned_rows"] - len(rows) >= 0, "PLANNED_DENOMINATORS")
    files = {x["path"]: x for x in manifest["files"]}
    need(len(files) == len(rows) == len(manifest["files"]) and set(files) == {r["pcm_path"] for r in rows},
         "EXACT_SNAPSHOT_FILE_INVENTORY")
    for row in rows:
        need(all(row[k] == value for k, value in metadata[row["row_id"]].items()), "SNAPSHOT_LINEAGE_OR_CONDITION_CHANGED")
        item = release["evidence"][row["row_id"]]
        need(row["evidence_sha256"] == object_hash(item) and item["decision"] == row["condition_id"]
             and item["evidence_status"][manifest["candidate"]] == row["evidence_status"], "FROZEN_ROW_EVIDENCE")
        need(type(row["label"]) is int and row["label"] in (0, 1)
             and row["evidence_status"] == ("SUPPORTED_TARGET" if row["label"] else "SUPPORTED_NON_TARGET"),
             "UNKNOWN_NEVER_BACKGROUND")
        record = files[row["pcm_path"]]
        raw = member(root, row["pcm_path"], row["pcm_sha256"], 1024 * 1024)
        need(record["sha256"] == row["pcm_sha256"] and record["bytes"] == len(raw) == 2 * row["pcm_samples"]
             and 6400 <= row["pcm_samples"] <= 256000, "PCM_INTEGRITY")
    allowed = set(files) | {"MANIFEST.json", "QUALIFICATION.json", "SNAPSHOT.json"}
    need({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == allowed,
         "UNDECLARED_SNAPSHOT_FILE")
    return manifest, digest((root / "SNAPSHOT.json").read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "corpus", "rules", "confirmation-root", "confirmation", "output", "release-output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, required=True)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    args = parser.parse_args()
    build_snapshot(args.root, read_json(args.corpus), read_json(args.rules), args.confirmation_root,
                   read_json(args.confirmation), args.candidate, args.arm, args.output, args.release_output)
    pin = digest(args.release_output.read_bytes())
    verify_snapshot(args.output, args.candidate, release_path=args.release_output, release_sha256=pin)
    print("TRAIN_DEV_SNAPSHOT_VERIFIED; promotion_allowed=false; release_sha256=" + pin)


if __name__ == "__main__":
    main()
