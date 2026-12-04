"""Build the two independent V7 synthetic admission manifests from one immutable G2 packet.

For a registered pronunciation study, replay its producer verifier before admission.
The sixth study also re-derives registered encoder features during this readback.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import english_kws_dual_track_v7_silver as admission
import english_kws_dual_track_v7_train as trainer
import english_kws_v7_final_ipa as ipa
import english_kws_v7_b58 as b58
import english_kws_v7_composite as composite
import english_kws_v7_seventh as seventh


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_json(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "REGULAR_INPUT_JSON")
    return json.loads(path.read_bytes(), object_pairs_hook=admission.unique_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def write_once(path, value):
    path = Path(path)
    raw = admission.canonical(value) + b"\n"
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
    return {"path": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def verify_packet_inventory(packet, corpus, evidence, *, open_roles=("train", "development")):
    """Authenticate only metadata and TRAIN/DEV payloads; never read reserved-role bytes."""
    inventory_path = packet / "FILES.json"
    inventory = read_json(inventory_path)
    require(isinstance(inventory.get("schema"), str)
            and inventory["schema"].startswith("english-kws-dual-track-v7")
            and isinstance(inventory.get("files"), list), "G2_PACKET_FILE_INVENTORY")
    entries = {}
    for item in inventory["files"]:
        require(isinstance(item, dict) and set(item) == {"path", "bytes", "sha256"},
                "G2_PACKET_FILE_ENTRY")
        name = admission.safe_relative(item["path"])
        require(name not in entries and type(item["bytes"]) is int and item["bytes"] >= 0
                and isinstance(item["sha256"], str) and len(item["sha256"]) == 64,
                "G2_PACKET_FILE_UNIQUE_AND_SIZED")
        entries[name] = item
    required = {"CORPUS_MANIFEST.json", "FINAL_IPA_EVIDENCE.json", "EXECUTION_PLAN.json"}
    required.update(ipa.FORMAL_JOURNAL_FILES.values())
    required.update("gates/" + role + ".json" for role in ipa.GATES)
    required.update("observations/" + provider + "/sealed.json" for provider in ipa.PROVIDERS)
    if ipa.native_scorer(evidence):
        registration=dict(scorer_sha256=evidence["scorer_sha256"],scoring_protocol_sha256=evidence["protocol_sha256"])
        required.update(ipa.g1_directory(registration) + "/" + name for name in ipa.g1_files(registration))
        if ipa.scoring_generation(registration)=="r17":
            required.update("scoring/r17/" + name for name in ipa.R17_SCORING_FILES)
        elif ipa.scoring_generation(registration)=="r35":
            import r35_g2
            required.update("scoring/r35/" + name for name in r35_g2.SCORING_FILES)
    if "model_preparation_sha256" in corpus:
        required.add("MODEL_PREPARATION.json")
    require(required <= set(entries) and "FILES.json" not in entries,
            "G2_PACKET_REQUIRED_FILES")
    observations = {item["pcm_sha256"]: item for item in evidence.get("rows", [])}
    allowed = set(required)
    raw_bases = {}
    for row in corpus.get("rows", []):
        if row.get("role") not in open_roles or row.get("generation_status") != "success":
            continue
        allowed.update((row["pcm_path"], row["wav_path"]))
        if "MODEL_PREPARATION.json" in required:
            base_id = admission.safe_relative(row.get("base_id"))
            require("/" not in base_id, "SAFE_NATIVE_BASE_ID")
            base_name = "bases/" + base_id + ".wav"
            receipt_name = "bases/" + base_id + ".returned.json"
            base_identity = (row["base_wav_sha256"], row["source_group_id"], row["role"], row["requested_text"],
                             ipa.condition(row["cell_id"]))
            require(raw_bases.setdefault(base_id, base_identity) == base_identity, "NATIVE_BASE_SOURCE_IDENTITY")
            allowed.update((base_name, receipt_name))
        observed = observations.get(row["pcm_sha256"])
        require(isinstance(observed, dict), "TRAIN_DEV_EVIDENCE_ROW")
        for provider in ipa.PROVIDERS:
            allowed.update(admission.observer_paths(provider, admission.safe_relative(observed["id"])))
    require(allowed <= set(entries), "TRAIN_DEV_PACKET_FILES_PRESENT")
    total_bytes = 0
    for name in sorted(allowed):
        item = entries[name]
        raw = admission.read_member(packet, name, item["sha256"], limit=4 * 1024 * 1024)
        require(len(raw) == item["bytes"], "TRAIN_DEV_PACKET_FILE_BYTE_COUNT")
        total_bytes += len(raw)
    require(len(raw_bases) == 80 and len({v[0] for v in raw_bases.values()}) == 80,
            "FINAL_IPA_EIGHTY_INDEPENDENT_MOTHERS")
    base_counts = Counter((v[1], v[4]) for v in raw_bases.values())
    for group in corpus["source_groups"]:
        group_id = group["source_group_id"]
        require(all(base_counts[group_id, label] == (2 if label in {"MERO", "VOSEN", "OPEN_PLAIN"} else 1)
                    for label in ("MERO", "VOSEN", "MEMO", "NERO", "BOSEN_S", "BOSEN_Z", "OPEN_PLAIN")),
                "FINAL_IPA_FORMAL_GROUP_MOTHERS")
    references = {g["source_group_id"]: g["lineage"]["reference_pcm_sha256"] for g in corpus["source_groups"]}
    for base_id, (base_sha, group_id, role, requested_text, condition) in raw_bases.items():
        base = entries["bases/" + base_id + ".wav"]
        receipt = read_json(packet / "bases" / (base_id + ".returned.json"))
        verify_native_mode(receipt, corpus)
        tokens = receipt.get("input_token_ids")
        require(receipt.get("reference_pcm_sha256") == references[group_id]
                and receipt.get("input_mode") == ("spelling" if condition == "OPEN_PLAIN" else "explicit")
                and isinstance(tokens, list) and tokens and all(type(token) is int and token >= 0 for token in tokens),
                "REGISTERED_FORMAL_INPUT_MODE_AND_NATIVE_TOKENS")
        with wave.open(str(packet / "bases" / (base_id + ".wav")), "rb") as wav:
            require(wav.getframerate() > 0 and wav.getnframes() > 0, "NATIVE_BASE_WAVEFORM_GEOMETRY")
            base_samples_16k = wav.getnframes() * 16000 / wav.getframerate()
        for row in corpus["rows"]:
            if row["base_id"] != base_id:
                continue
            if row["cell_id"].endswith("-slow"):
                require(row["pcm_samples"] > base_samples_16k, "MEASURED_SLOWER_THAN_MOTHER")
            elif row["cell_id"].endswith("-fast"):
                require(row["pcm_samples"] < base_samples_16k, "MEASURED_FASTER_THAN_MOTHER")
        require(base["sha256"] == base_sha and receipt.get("base_id") == base_id
                and receipt.get("donor_id") == group_id and receipt.get("donor_role") == role
                and receipt.get("requested_text") == requested_text
                and receipt.get("base_wav_sha256") == base_sha and receipt.get("base_wav_bytes") == base["bytes"]
                and receipt.get("native_attempts") == 1 and receipt.get("native_returned") is True
                and receipt.get("model_path_sha256") == corpus["model_gguf_sha256"]
                and receipt.get("runtime_commit") == corpus["generator"]["commit"],
                "NATIVE_BASE_RECEIPT_AND_BYTES")
    raw = inventory_path.read_bytes()
    return {
        "files_manifest_sha256": admission.sha(raw),
        "file_count": len(entries),
        "verified_bytes": total_bytes,
        "opened_roles": list(open_roles),
        "opened_file_count": len(allowed),
        "calibration_files_opened": False,
        "locked_test_files_opened": False,
    }


def verify_native_mode(receipt, corpus):
    mode = corpus["runtime_mode"]
    require(receipt.get("runtime_mode") == mode and receipt.get("tts_binary_sha256") == corpus["tts_binary_sha256"],
            "NATIVE_TTS_BINARY_AND_MODE")
    seed = receipt.get("seed")
    line = receipt.get("native_decode_stderr_line")
    if mode == "upstream-random-device":
        require(seed is None and line is None, "UPSTREAM_RUNTIME_HAS_NO_SEED_RECEIPT")
        return
    require(type(seed) is int and 0 <= seed <= 0xffffffff and isinstance(line, str)
            and line.startswith("V7_DECODE "), "ACTUAL_SEEDED_CLI_RECEIPT_REQUIRED")
    actual = json.loads(line[len("V7_DECODE "):], object_pairs_hook=admission.unique_pairs)
    require(type(actual.get("seed")) is int and actual["seed"] == seed
            and all(type(actual.get(key)) is int for key in ("target_tokens", "generated_frames", "max_frames", "stop_step"))
            and actual["target_tokens"] > 0 and 0 < actual["generated_frames"] <= actual["max_frames"]
            and type(actual.get("reached_frame_limit")) is bool
            and actual["reached_frame_limit"] == (actual["generated_frames"] == actual["max_frames"])
            and actual.get("stop_ignored") is False, "ACTUAL_SEEDED_CLI_GENERATION_FACTS")
    if mode == "research-uint32-seed-native-token-plan":
        token_line = receipt.get("native_token_input_stderr_line")
        require(isinstance(token_line,str) and token_line.startswith("V7_TOKEN_INPUT "),
                "CHECKED_NATIVE_TOKEN_INPUT_RECEIPT")
        tokens=json.loads(token_line[len("V7_TOKEN_INPUT "):],object_pairs_hook=admission.unique_pairs)
        require(tokens.get("schema")=="voxcpm-research-checked-input-v1"
                and tokens.get("target_ids")==receipt.get("input_token_ids")
                and tokens.get("conditioning_ids")==receipt.get("conditioning_token_ids")
                and isinstance(tokens.get("target_ids"),list) and tokens["target_ids"]
                and isinstance(tokens.get("conditioning_ids"),list) and tokens["conditioning_ids"]
                and all(type(n) is int and n>0 for n in tokens["target_ids"]+tokens["conditioning_ids"])
                and tokens["conditioning_ids"][-1]==101
                and tokens.get("token_plan_sha256")==receipt.get("token_plan_sha256")
                and trainer.is_digest(tokens["token_plan_sha256"])
                and actual["target_tokens"]==len(tokens["target_ids"])
                and actual["max_frames"]==min(6*len(tokens["target_ids"])+10,2000)
                and actual["reached_frame_limit"] is False
                and actual["generated_frames"]==actual["stop_step"]+1,
                "CHECKED_NATIVE_IDS_AND_TEXT_DERIVED_CAP")


def verify_model_preparation(packet, corpus, bundle):
    """Verify the producer's preserved MODEL_PREPARATION.json against the source contract."""
    raw = admission.read_member(packet, "MODEL_PREPARATION.json", corpus.get("model_preparation_sha256"))
    prep = json.loads(raw, object_pairs_hook=admission.unique_pairs)
    model = bundle["model"]
    mode = bundle.get("runtime_mode")
    require(isinstance(mode, str) and mode in trainer.RUNTIME_VARIANTS and corpus.get("runtime_mode") == mode
            and prep.get("tts_binary_sha256") == bundle.get("tts_binary_sha256"),
            "NATIVE_RESEARCH_RUNTIME_SELECTION")
    expected = {
        "runtime_mode": mode, "upstream_tts_source_sha256": trainer.UPSTREAM_TTS_SOURCE_SHA256,
        **trainer.RUNTIME_VARIANTS[mode], "model_gguf_sha256": bundle["model_gguf_sha256"],
        "model_repository": model["repository"], "model_revision": model["revision"],
        "model_files_sha256": model["files"], "model_license": model["license"],
        "quantization": model["quantization"], "training_allowed": False,
        "model_python_repository": bundle["model_python"]["repository"],
        "model_python_commit": bundle["model_python"]["commit"],
        "model_python_audio_vae_sha256": bundle["model_python"]["audio_vae_sha256"],
        "converter_script_sha256": "9be782fc1908f0d4a733005b2534f927ad1e02a0af97b5581a61cc6077a9e84c",
    }
    for prefix, pin in (("runtime", bundle["generator"]), ("converter", bundle["converter"])):
        expected.update({prefix + "_" + key: pin[key] for key in ("repository", "commit", "license")})
    require(all(prep.get(key) == value for key, value in expected.items()), "MODEL_PREPARATION_PIN_MISMATCH")
    for key in ("model_gguf_sha256", "tts_binary_sha256"):
        require(trainer.is_digest(prep.get(key)) and prep[key] == corpus.get(key), "GENERATED_WITH_BOUND_" + key)
    return corpus["model_preparation_sha256"]


def build_readiness(joined, packet_identity):
    summary = joined["summary"]
    candidate_results = summary["candidate_results"]
    return {
    "schema": "english-kws-dual-track-v7-g3-training-readiness-v1",
    "opened_roles": summary.get("opened_roles"),
    "calibration_pcm_opened": summary.get("calibration_pcm_opened"),
    "locked_test_pcm_opened": summary.get("locked_test_pcm_opened"),
    "source_run": summary.get("source_run"),
    "packet_files_manifest_sha256": packet_identity["files_manifest_sha256"],
    "packet_file_count": packet_identity["file_count"],
    "packet_verified_bytes": packet_identity["verified_bytes"],
    "status": "READY_FOR_G3_BUDGET_DECLARATION" if summary["data_admitted"] else "STOP_INCOMPLETE_SOURCE_ADMISSION",
    "data_admitted": summary["data_admitted"],
    "training_authorized": False,
    "optimizer_updates": 0,
    "kws_model_forwards": 0,
    "requires_independent_candidate_budgets": True,
    "candidate_manifests": {
        candidate: {
            "sha256": candidate_results[candidate]["manifest_sha256"],
            "training_snapshot_allowed": candidate_results[candidate]["training_snapshot_allowed"],
            "eligible_train_rows": candidate_results[candidate]["eligible_train_rows"],
            "balanced_groups_by_role": candidate_results[candidate]["balanced_groups_by_role"],
            "tier_counts": candidate_results[candidate]["tier_counts"],
        }
        for candidate in admission.CANDIDATES
    },
    "development_used_for_training": False,
    "calibration_used_for_training": False,
    "locked_test_used_for_training_or_mining": False,
    "locked_kws_audio_opened": False,
    "human_gold": False,
    "independent_real_quality_claims_allowed": False,
    "physical_ssc305_claims_allowed": False,
    "product_promotion_allowed": False,
    }



def write_bytes_once(path, raw):
    path = Path(path)
    require(isinstance(raw, bytes), "SNAPSHOT_BYTES_REQUIRED")
    require(not path.exists() and not path.is_symlink(), "NEW_SNAPSHOT_FILE")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
    return {"path": path.name, "bytes": len(raw), "sha256": admission.sha(raw)}


def build_training_snapshot(packet, output, candidate, manifest, source_run, packet_identity):
    """Create a candidate-only TRAIN+DEV artifact; calibration/locked bytes never enter it."""
    require(candidate in admission.CANDIDATES, "KNOWN_SNAPSHOT_CANDIDATE")
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), "NEW_CANDIDATE_SNAPSHOT_DIRECTORY")
    rows = [row for row in manifest.get("rows", [])
            if row.get("role") in ("train", "development")
            and row.get("tier") == "silver"
            and row.get("research_class") in (0, 1)
            and (row.get("role") != "train" or row.get("training_eligible") is True)]
    groups = [group for group in manifest.get("source_group_roles", [])
              if group.get("role") in ("train", "development")]
    role_counts = Counter(group.get("role") for group in groups)
    require(role_counts == Counter({"train": 6, "development": 2}),
            "TRAIN_DEV_ONLY_SOURCE_GROUP_COUNTS")
    require(len({group.get("source_group_id") for group in groups}) == 8
            and len({group.get("source_speaker_id") for group in groups}) == 8,
            "TRAIN_DEV_SOURCE_GROUP_IDENTITY")
    require(rows and all(row.get("role") in ("train", "development") for row in rows),
            "TRAIN_DEV_ONLY_ROWS")
    require(not any(row.get("role") in ("calibration", "locked-test") for row in rows),
            "NO_CALIBRATION_OR_LOCKED_ROWS")
    output.mkdir(mode=0o700)
    snapshot_rows = []
    file_entries = []
    total_bytes = 0
    for row in rows:
        row_id = admission.safe_relative(row.get("id"))
        require("/" not in row_id and "\\" not in row_id, "SAFE_SNAPSHOT_ROW_ID")
        pcm = admission.read_member(packet, row["pcm_path"], row["pcm_sha256"], limit=1024 * 1024)
        wav = admission.read_member(packet, row["wav_path"], row["wav_sha256"], limit=4 * 1024 * 1024)
        require(len(pcm) == row["pcm_samples"] * 2, "SNAPSHOT_PCM_GEOMETRY")
        require(admission.sha(pcm) == row["pcm_sha256"]
                and admission.sha(wav) == row["wav_sha256"], "SNAPSHOT_SOURCE_BYTE_IDENTITY")
        pcm_name = "audio/" + row_id + ".pcm"
        wav_name = "audio/" + row_id + ".wav"
        file_entries.append(write_bytes_once(output / pcm_name, pcm) | {"path": pcm_name})
        file_entries.append(write_bytes_once(output / wav_name, wav) | {"path": wav_name})
        total_bytes += len(pcm) + len(wav)
        kept = {
            key: value for key, value in row.items()
            if key not in {
                "evidence_refs", "observed_phrase", "human_gold",
                "final_native_pronunciation_verified",
                "independent_real_quality_claims_allowed",
            }
        }
        kept["pcm_path"] = pcm_name
        kept["wav_path"] = wav_name
        snapshot_rows.append(kept)
    snapshot_rows.sort(key=lambda item: item["id"])
    training_plan = read_json(ROOT / "configs/research/english-kws-dual-track-v7-training-plan.json")
    candidate_plan = training_plan["candidates"][candidate]
    snapshot_manifest = {
        "schema": "english-kws-dual-track-v7-training-snapshot-manifest-v1",
        "candidate": candidate,
        "candidate_id": candidate_plan["candidate_id"],
        "phrase": candidate_plan["phrase"],
        "locale": candidate_plan.get("locale", "en-US"),
        "ipa": candidate_plan["ipa"],
        "ctc_tokens": candidate_plan["token_labels"],
        "ctc_token_ids": candidate_plan["token_ids"],
        "source_plan_sha256": manifest["source_plan_sha256"],
        "final_ipa": manifest["final_ipa"],
        "source_run": source_run,
        "source_groups": groups,
        "role_counts": {"train": 6, "development": 2},
        "rows": snapshot_rows,
        "training_rows": sum(row["role"] == "train" and row["training_eligible"] for row in snapshot_rows),
        "development_rows": sum(row["role"] == "development" and row["tier"] == "silver"
                                and row["research_class"] in (0, 1) for row in snapshot_rows),
        "training_snapshot_allowed": True,
        "calibration_rows_included": False,
        "locked_test_rows_included": False,
        "calibration_labels_included": False,
        "locked_test_labels_included": False,
        "calibration_audio_included": False,
        "locked_test_audio_included": False,
        "optimizer_updates": 0,
        "kws_model_forwards": 0,
        "product_promotion_allowed": False,
    }
    manifest_raw = admission.canonical(snapshot_manifest) + b"\n"
    write_bytes_once(output / "MANIFEST.json", manifest_raw)
    file_entries.append({
        "path": "MANIFEST.json", "bytes": len(manifest_raw),
        "sha256": admission.sha(manifest_raw),
    })
    file_entries.sort(key=lambda item: item["path"])
    inventory = {
        "schema": "english-kws-dual-track-v7-training-snapshot-files-v1",
        "candidate": candidate,
        "files": file_entries,
    }
    inventory_raw = admission.canonical(inventory) + b"\n"
    write_bytes_once(output / "FILES.json", inventory_raw)
    snapshot = {
        "schema": "english-kws-dual-track-v7-training-snapshot-v1",
        "candidate": candidate,
        "candidate_id": manifest["candidate_id"],
        "source_run": source_run,
        "source_plan_sha256": manifest["source_plan_sha256"],
        "final_ipa": manifest["final_ipa"],
        "source_candidate_manifest_sha256": admission.sha(admission.canonical(manifest)),
        "source_packet_files_manifest_sha256": packet_identity["files_manifest_sha256"],
        "manifest_sha256": admission.sha(manifest_raw),
        "files_manifest_sha256": admission.sha(inventory_raw),
        "file_count": len(file_entries),
        "verified_bytes": total_bytes + len(manifest_raw),
        "training_rows": snapshot_manifest["training_rows"],
        "development_rows": snapshot_manifest["development_rows"],
        "role_counts": {"train": 6, "development": 2},
        "calibration_rows_included": False,
        "locked_test_rows_included": False,
        "calibration_labels_included": False,
        "locked_test_labels_included": False,
        "calibration_audio_included": False,
        "locked_test_audio_included": False,
        "locked_test_access_in_training_job": False,
        "optimizer_updates": 0,
        "kws_model_forwards": 0,
        "product_promotion_allowed": False,
    }
    write_once(output / "SNAPSHOT.json", snapshot)
    return snapshot


def build_training_snapshots(packet, output, joined, packet_identity):
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), "NEW_TRAINING_SNAPSHOT_ROOT")
    output.mkdir(mode=0o700, parents=True)
    result = {}
    for candidate in admission.CANDIDATES:
        manifest = joined["candidate_manifests"][candidate]
        if not manifest["training_snapshot_allowed"]:
            continue
        result[candidate] = build_training_snapshot(
            packet, output / candidate, candidate, manifest,
            joined["summary"].get("source_run"), packet_identity)
    return result


def run(packet, output, snapshots_output=None, *, registration_sha256=None, b58_inputs=None, sixth_inputs=None, seventh_inputs=None, native_runtime=None,
        producer_repo=None, blind_result_commit=None, blind_result_sha256=None, verify_g1=None):
    packet_input = Path(packet)
    require(packet_input.is_dir() and not packet_input.is_symlink(), "IMMUTABLE_G2_PACKET_DIRECTORY")
    packet = packet_input.resolve()
    output = Path(output)
    require(not output.exists() and output.parent.is_dir(), "NEW_ADMISSION_OUTPUT_DIRECTORY")
    plan_path = packet / "EXECUTION_PLAN.json"
    requested = plan_path.is_file() and read_json(plan_path).get("final_ipa", {})
    protocol = requested.get("protocol_sha256") if isinstance(requested, dict) else None
    b58_selected = registration_sha256 == b58.REGISTRATION or protocol == b58.IDENTITY["protocol_sha256"]
    sixth_selected = registration_sha256 == composite.REGISTRATION or protocol == composite.PROTOCOL
    seventh_selected = registration_sha256 == seventh.REGISTRATION or protocol == seventh.PROTOCOL
    require(sum((b58_selected, sixth_selected, seventh_selected)) <= 1, "CONFLICTING_REGISTERED_G1_PROTOCOLS")
    if b58_selected or sixth_selected or seventh_selected:
        prefix = "B58" if b58_selected else "SIXTH" if sixth_selected else "SEVENTH"
        require(verify_g1 in (None, "calibration", "blind"), prefix + "_G1_ROLE")
        require(verify_g1 is None or snapshots_output is None, prefix + "_DIAGNOSTIC_HAS_NO_TRAINING_SNAPSHOTS")
        args = dict(producer_repo=producer_repo, registration_sha256=registration_sha256,
                    result_commit=blind_result_commit, result_sha256=blind_result_sha256,
                    calibration_only=verify_g1 == "calibration")
        if b58_selected:
            require(sixth_inputs is None and seventh_inputs is None and native_runtime is None, "B58_UNEXPECTED_SIXTH_INPUTS")
            receipt = b58.replay(inputs=b58_inputs, **args)
        elif sixth_selected:
            require(b58_inputs is None and seventh_inputs is None, "SIXTH_UNEXPECTED_B58_INPUTS")
            require(protocol in (None, composite.PROTOCOL), "SIXTH_PLAN_PROTOCOL_MISMATCH")
            receipt = composite.replay(inputs=sixth_inputs, native_runtime=native_runtime, **args)
        else:
            require(b58_inputs is None and sixth_inputs is None, "SEVENTH_INCOMPATIBLE_PRIOR_INPUTS")
            require(protocol in (None, seventh.PROTOCOL), "SEVENTH_PLAN_PROTOCOL_MISMATCH")
            receipt = seventh.replay(inputs=seventh_inputs, native_runtime=native_runtime, **args)
        if verify_g1 is not None:
            output.mkdir(mode=0o700)
            write_once(output / "G1_READBACK.json", receipt)
            print(json.dumps(receipt, sort_keys=True))
            return receipt
        require(receipt["batches"]["scorer_blind"]["passed"], prefix + "_REGISTERED_G1_BLIND_FAILED")
        if seventh_selected:
            require(plan_path.is_file() and protocol == seventh.PROTOCOL, "SEVENTH_REGISTERED_G2_PACKET_REQUIRED")
        if sixth_selected:
            raise ValueError("SIXTH_DOWNSTREAM_G2_FORMAL_PACKET_REQUIRED")
        if b58_selected:
            require(plan_path.is_file() and protocol == b58.IDENTITY["protocol_sha256"], "B58_DOWNSTREAM_FORMAL_PLAN_REQUIRED")
    else:
        require(all(value is None for value in (b58_inputs, sixth_inputs, seventh_inputs, native_runtime, producer_repo,
                        blind_result_commit, blind_result_sha256, verify_g1)), "B58_INDEPENDENT_SOURCE_PIN_REQUIRED")
    corpus = read_json(packet / "CORPUS_MANIFEST.json")
    evidence = read_json(packet / "FINAL_IPA_EVIDENCE.json")
    gates = {role: read_json(packet / "gates" / (role + ".json")) for role in ipa.GATES}
    plan = read_json(packet / "EXECUTION_PLAN.json")
    training_plan = trainer.load_plan()
    bundle = plan.get("source_bundle")
    registration = ipa.pins(plan.get("final_ipa"))
    require(ipa.digest(registration) == registration_sha256, "INDEPENDENT_REGISTRATION_HASH")
    require(isinstance(bundle, dict) and bundle.get("model_gguf_sha256") == registration["model_gguf_sha256"]
            and bundle.get("runtime_mode") in trainer.RESEARCH_RUNTIMES
            and bundle.get("donor_reference") == registration["source_lineage_sha256"], "REGISTERED_SEEDED_MODEL_PACKAGE")
    source_contract = trainer.verify_source_bundle_contract(bundle, corpus, training_plan)
    require(source_contract["source_plan_sha256"] == plan.get("source_plan_sha256"),
            "G2_EXECUTION_PLAN_SOURCE_HASH")
    source_contract["model_preparation_sha256"] = verify_model_preparation(packet, corpus, bundle)
    source_contract["runtime_mode"] = corpus["runtime_mode"]
    source_contract["tts_binary_sha256"] = corpus["tts_binary_sha256"]
    if training_plan["enabled"]:
        release = training_plan["research_release"]
        require(release["final_ipa"] == registration, "REVIEWED_FINAL_IPA_REGISTRATION")
        require(all(source_contract[key] == release[key] for key in ("runtime_mode", "tts_binary_sha256")),
                "REGISTERED_RUNTIME_SELECTION")
    open_roles = ("train", "development")
    packet_identity = verify_packet_inventory(packet, corpus, evidence, open_roles=open_roles)
    profile = read_json(ROOT / "configs/research/english-pronunciation-profile-20261115.json")
    joined = admission.build_admission(corpus, evidence, packet, profile=profile, plan=plan, gates=gates,
                                       open_roles=open_roles)
    output.mkdir(mode=0o700)
    files = []
    summary = joined["summary"]
    candidate_results = summary["candidate_results"]
    files.append(write_once(output / "SUMMARY.json", summary))
    for candidate in admission.CANDIDATES:
        manifest = joined["candidate_manifests"][candidate]
        name = "HEY_" + candidate + "_V7_MANIFEST.json"
        files.append(write_once(output / name, manifest))
    gate = build_readiness(joined, packet_identity)
    gate["source_contract"] = source_contract
    gate["final_ipa"] = registration
    files.append(write_once(output / "G3_READINESS.json", gate))
    files.append(write_once(output / "TRAINING_CONFIRMATION.json", {
        "schema": "kws-final-ipa-training-release-v1", "gates": gates, "final_ipa": registration,
        "runtime_mode": corpus["runtime_mode"], "tts_binary_sha256": corpus["tts_binary_sha256"],
    }))
    snapshots = None
    if snapshots_output is not None and any(result["training_snapshot_allowed"] for result in candidate_results.values()):
        snapshots = build_training_snapshots(packet, snapshots_output, joined, packet_identity)
        snapshot_index = {
            "schema": "english-kws-dual-track-v7-training-snapshots-index-v1",
            "candidates": snapshots,
            "calibration_or_locked_content_included": False,
        }
        files.append(write_once(output / "TRAINING_SNAPSHOTS.json", snapshot_index))
    inventory = {
        "schema": "english-kws-dual-track-v7-admission-files-v1",
        "packet_corpus_sha256": summary["corpus_sha256"],
        "packet_evidence_sha256": summary["evidence_sha256"],
        "files": files,
    }
    write_once(output / "FILES.json", inventory)
    print(json.dumps({
        "status": gate["status"],
        "data_admitted": gate["data_admitted"],
        "training_authorized": False,
        "candidate_manifests": gate["candidate_manifests"],
        "training_snapshots_created": snapshots is not None,
        "training_snapshot_candidates": sorted(snapshots) if snapshots is not None else [],
        "new_kws_model_calls": 0,
        "optimizer_updates": 0,
    }, sort_keys=True))
    return gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshots-output", type=Path)
    parser.add_argument("--registration-sha256", required=True,
                        help="reviewed v1 registration digest or registered source publication byte hash")
    parser.add_argument("--b58-inputs", type=Path, help="operator-selected JSON with both raw G1 runs and three history inputs")
    parser.add_argument("--sixth-inputs", type=Path, help="registered sixth private archive, study and history descriptor")
    parser.add_argument("--seventh-inputs", type=Path, help="registered seventh study, complete history and verified model archive descriptor")
    parser.add_argument("--native-runtime", type=Path, help="operator-selected native runtime for the registered acoustic verifier")
    parser.add_argument("--producer-repo", type=Path, help="kws-data Git object database containing the published study")
    parser.add_argument("--blind-result-commit", help="independently verified public blind-result commit")
    parser.add_argument("--blind-result-sha256", help="independently verified raw hash of the public blind result")
    parser.add_argument("--verify-g1", choices=["calibration", "blind"], help="write a diagnostic readback only")
    args = parser.parse_args()
    run(args.packet, args.output, args.snapshots_output, registration_sha256=args.registration_sha256,
        b58_inputs=args.b58_inputs, sixth_inputs=args.sixth_inputs, seventh_inputs=args.seventh_inputs, native_runtime=args.native_runtime,
        producer_repo=args.producer_repo, blind_result_commit=args.blind_result_commit,
        blind_result_sha256=args.blind_result_sha256, verify_g1=args.verify_g1)


if __name__ == "__main__":
    main()
