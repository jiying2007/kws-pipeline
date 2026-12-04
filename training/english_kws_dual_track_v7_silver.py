"""Strict candidate-relative V7 synthetic machine admission.

No model inference, TTS, optimizer or human-gold claims occur here. The module
verifies the original PCM/WAV and four blind observer captures, then creates two
independent candidate manifests. A successful data snapshot is only eligible
for a separately budgeted G3 training decision; it never authorizes an optimizer.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "english_kws_v7"))
import english_kws_v7_final_ipa as ipa

SCHEMA = "english-kws-dual-track-v7-machine-admission-v2"
CORPUS_SCHEMA = "english-kws-dual-track-v7-voice-clone-corpus-v1"
EVIDENCE_SCHEMA = "english-kws-dual-track-v7-voice-clone-machine-evidence-v1"
CAPTURE_SCHEMA = "english-kws-dual-track-v7-voice-clone-observer-capture-v1"
ROLES = ("train", "development")
CANDIDATES = ("VOSEN", "MERO")
IDENTITY_KEYS = ("recognizer_id", "model_family", "model_sha256", "decode_config_sha256")
SOURCE_KEYS = ("source_group_id", "source_speaker_id", "source_speaker_index", "voice_family", "role")
CELL_KEYS = ("cell_id", "requested_text", "requested_class", "pronunciation_hypothesis")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
SAFE_REL = re.compile(r"[A-Za-z0-9_./-]+\Z")

# The original decoder settings are retained so drift is observable.
OBSERVER_PINS_PATH = Path(__file__).resolve().parents[1] / "configs/research/english-kws-v7-voxcpm-observers.json"
OBSERVER_PINS = json.loads(OBSERVER_PINS_PATH.read_bytes())
MIN_SAMPLES = 6400
MAX_SAMPLES = 28672

EXPECTED_CELLS = {
    "vosen-slow": ("Hey Vosen.", 1, "target", "heɪ vˈoʊsən", 1.08, {"VOSEN": 1, "MERO": 0}),
    "vosen-normal": ("Hey Vosen.", 1, "target", "heɪ vˈoʊsən", 1.0, {"VOSEN": 1, "MERO": 0}),
    "vosen-fast": ("Hey Vosen.", 1, "target", "heɪ vˈoʊsən", 0.92, {"VOSEN": 1, "MERO": 0}),
    "mero-slow": ("Hey Mero.", 2, "target", "heɪ mˈɛɹoʊ", 1.08, {"VOSEN": 0, "MERO": 1}),
    "mero-normal": ("Hey Mero.", 2, "target", "heɪ mˈɛɹoʊ", 1.0, {"VOSEN": 0, "MERO": 1}),
    "mero-fast": ("Hey Mero.", 2, "target", "heɪ mˈɛɹoʊ", 0.92, {"VOSEN": 0, "MERO": 1}),
    "bosen-s": ("Hey Bosen.", 0, "contrast-negative", "heɪ bˈoʊsən", 1.0, {"VOSEN": 0, "MERO": 0}),
    "bosen-z": ("Hey Bosen.", 0, "contrast-negative", "heɪ bˈoʊzən", 1.0, {"VOSEN": 0, "MERO": 0}),
    "memo": ("Hey Memo.", 0, "contrast-negative", "heɪ mˈɛmoʊ", 1.0, {"VOSEN": 0, "MERO": 0}),
    "nero": ("Hey Nero.", 0, "contrast-negative", "heɪ nˈɛɹoʊ", 1.0, {"VOSEN": 0, "MERO": 0}),
    "hello": ("Hello there.", 0, "ordinary-negative", "həlˈoʊ ðɛɹ", 1.0, {"VOSEN": 0, "MERO": 0}),
    "morning": ("Good morning.", 0, "ordinary-negative", "ɡʊd ˈmɔɹnɪŋ", 1.0, {"VOSEN": 0, "MERO": 0}),
}

RULES = {
    "rule_id": "english-kws-final-ipa-formal96-v1",
    "protocol_sha256": ipa.REGISTRY_SHA256,
    "asr_use": "diagnostics_only",
    "unknown_is_background": False,
    "tiers": {"silver": 1.0, "unknown": 0.0},
}
RULES_SHA256 = hashlib.sha256(json.dumps(
    RULES, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
).encode("utf-8")).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def safe_relative(name):
    require(type(name) is str and name and SAFE_REL.fullmatch(name) is not None,
            "SAFE_RELATIVE_PATH")
    path = PurePosixPath(name)
    require(not path.is_absolute() and path.as_posix() == name
            and not any(part in ("", ".", "..", ".git") for part in path.parts),
            "SAFE_RELATIVE_PATH")
    return name


def read_member(root, relative, expected_sha, *, limit=4 * 1024 * 1024):
    name = safe_relative(relative)
    require(type(expected_sha) is str and HEX64.fullmatch(expected_sha) is not None,
            "MEMBER_SHA256")
    path = Path(root)
    for part in PurePosixPath(name).parts:
        path = path / part
        require(not path.is_symlink(), "SYMLINK_MEMBER")
    require(path.is_file() and path.stat().st_size <= limit, "REGULAR_MEMBER_AND_SIZE")
    raw = path.read_bytes()
    require(sha(raw) == expected_sha, "MEMBER_SHA256_MISMATCH")
    return raw


def verify_pcm(row, root):
    pcm = read_member(root, row["pcm_path"], row["pcm_sha256"], limit=1024 * 1024)
    wav = read_member(root, row["wav_path"], row["wav_sha256"], limit=4 * 1024 * 1024)
    with wave.open(io.BytesIO(wav), "rb") as stream:
        samples = stream.getnframes()
        require((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getcomptype())
                == (1, 2, 16000, "NONE"), "ORIGINAL_MONO_PCM16_16K")
        require(samples == row["pcm_samples"] and len(pcm) == samples * 2, "ORIGINAL_SAMPLE_COUNT")
        decoded = stream.readframes(samples)
    require(decoded == pcm and sha(decoded) == row["pcm_sha256"], "WAV_PCM_BYTE_IDENTITY")
    require(row["sample_rate"] == 16000 and row["channels"] == 1, "PCM_DECLARED_GEOMETRY")
    verify_sample_count(samples)
    return pcm


def verify_sample_count(samples):
    require(type(samples) is int and MIN_SAMPLES <= samples <= MAX_SAMPLES, "MODEL_INPUT_GEOMETRY")


def observer_identity(provider):
    pin = OBSERVER_PINS[provider]
    return {
        "recognizer_id": provider,
        "model_family": pin["model_family"],
        "model_sha256": pin["model_sha256"],
        "decode_config_sha256": sha(canonical(pin["decode_config"])),
    }


def validate_plan(plan, profile):
    require(type(plan) is dict and plan.get("execution_stage") == "G2_SOURCE_GENERATION_AND_BLIND_OBSERVATION_ONLY",
            "V7_G2_EXECUTION_PLAN")
    require(plan.get("source_count") == 96 and plan.get("candidate_ids") == ["hey-vosen-v7", "hey-mero-v7"]
            and plan.get("observer_providers") == ["qwen", "whisper", "parakeet", "phoneme"],
            "V7_EXACT_SOURCE_AND_CANDIDATE_ROSTER")
    require(plan.get("source_role_counts") == {"train": 6, "development": 2},
            "V7_SOURCE_ROLE_COUNTS")
    require(plan.get("positive_min_samples") == 6400 and plan.get("positive_max_samples") == 28672,
            "V7_POSITIVE_GEOMETRY")
    require(plan.get("source_plan_sha256") and HEX64.fullmatch(plan["source_plan_sha256"]),
            "V7_SOURCE_PLAN_HASH")
    require(plan.get("training_allowed") is False and plan.get("promotion_allowed") is False
            and plan.get("new_kws_calls") == 0 and plan.get("optimizer_updates") == 0,
            "G2_CANNOT_AUTHORIZE_TRAINING_OR_PROMOTION")
    require(profile.get("schema") == "english-kws-pronunciation-profile-v4"
            and {item.get("id"): item.get("ipa") for item in profile.get("phrases", [])}
            == {"hey_mero": "/heɪ ˈmɛroʊ/", "hey_vosen": "/heɪ ˈvoʊsən/"}
            and all(item.get("final_pronunciation_frozen") is True for item in profile["phrases"]),
            "EXACT_CANONICAL_BRAND_PRONUNCIATIONS")
    return plan


def _validate_corpus(corpus, plan):
    require(corpus.get("schema") == CORPUS_SCHEMA,
            "V7_CORPUS_AND_EVIDENCE_SCHEMA")
    require(corpus.get("recipe_sha256") == plan.get("recipe_sha256")
            and corpus.get("preflight_sha256"), "V7_RECIPE_AND_PREFLIGHT_BINDING")
    rows = corpus.get("rows", [])
    require(len(rows) == 96, "COMPLETE_96_ROW_DENOMINATOR")
    statuses = [row.get("generation_status") for row in rows]
    allowed_statuses = {"success", "FAILED_NO_RETRY", "UNKNOWN_AFTER_START_NO_RETRY",
                        "POSITIVE_GEOMETRY_QUARANTINED", "MODEL_INPUT_GEOMETRY_QUARANTINED", "DUPLICATE_PCM_QUARANTINED",
                        "NOT_STARTED"}
    require(corpus.get("declared_count") == 96 and all(status in allowed_statuses for status in statuses)
            and corpus.get("valid_count") == statuses.count("success"),
            "96_ROW_TERMINAL_STATUS_AND_VALID_COUNT")
    require(len({row.get("id") for row in rows}) == 96
           ,
            "SOURCE_OBSERVER_ROSTER_IDENTITY")
    groups = corpus.get("source_groups", [])
    require(len(groups) == 8 and len({group.get("source_group_id") for group in groups}) == 8
            and len({group.get("source_speaker_id") for group in groups}) == 8,
            "EIGHT_UNIQUE_SOURCE_GROUPS_AND_SPEAKERS")
    require(Counter(group.get("role") for group in groups)
            == Counter({"train": 6, "development": 2}),
            "SOURCE_GROUP_6_2_2_2")
    group_by_id = {group["source_group_id"]: group for group in groups}
    cells_seen = set()
    rows_by_id = {}
    for row in rows:
        group = group_by_id.get(row.get("source_group_id"))
        cell = EXPECTED_CELLS.get(row.get("cell_id"))
        require(group is not None and cell is not None
                and all(row.get(key) == group[key] for key in SOURCE_KEYS),
                "ROW_SOURCE_GROUP_AND_ROLE_BINDING")
        expected_text, expected_class, expected_kind, expected_ipa, expected_scale, labels = cell
        require(row.get("requested_text") == expected_text
                and row.get("requested_class") == expected_class
                and row.get("kind") == expected_kind
                and row.get("raw_phonemes") == expected_ipa
                and row.get("length_scale") == expected_scale
                and row.get("candidate_labels") == labels,
                "ROW_CELL_IPA_SCALE_AND_CANDIDATE_RELATIVE_LABEL_BINDING")
        pair = (row["source_group_id"], row["cell_id"])
        require(pair not in cells_seen, "DUPLICATE_SOURCE_CELL")
        cells_seen.add(pair)
        rows_by_id[row["id"]] = row
    require(len(cells_seen) == 96, "EXACT_8_BY_12_SOURCE_CELL_ROSTER")
    return rows, group_by_id


def build_admission(corpus, evidence, root, *, profile, plan, gates, open_roles=ROLES):
    """Build candidate-relative manifests while opening only explicitly authorized roles.

    G3 passes ("train", "development"). Calibration and locked-test rows remain
    sealed placeholders: their audio, observer captures and labels are not read.
    """
    validate_plan(plan, profile)
    open_roles = tuple(open_roles)
    require(open_roles and len(set(open_roles)) == len(open_roles)
            and set(open_roles) <= set(ROLES)
            and {"train", "development"} <= set(open_roles),
            "AUTHORIZED_ADMISSION_ROLES")
    rows, groups = _validate_corpus(corpus, plan)
    registration = plan.get("final_ipa")
    ipa.verify_gates(gates, registration)
    if ipa.native_scorer(registration):
        files = {name: read_member(root, ipa.g1_directory(registration) + "/" + name, registration["g1_files"][name])
                 for name in ipa.g1_files(registration)}
        ipa.verify_r13_g1_files(files, gates, registration)
        if ipa.scoring_generation(registration)=="r17":
            ipa.verify_r13_score_binding(evidence,registration)
            binding=evidence.get("r17_binding",{})
            scored={name:read_member(root,"scoring/r17/"+name,binding.get(key)) for name,key in
                    (("ANONYMOUS.json","anonymous_sha256"),("UPSTREAM_R13.json","upstream_anonymous_sha256"))}
            anonymous=ipa.verify_r17_anonymous(scored["ANONYMOUS.json"],scored["UPSTREAM_R13.json"],
                                              binding,registration,json.loads(files["THRESHOLDS.json"])["thresholds"])
            require({r["id"]:(r["pcm_sha256"],r["research_decision"]) for r in anonymous["rows"]}
                    == {r["id"]:(r["pcm_sha256"],r["acoustic_id"]) for r in evidence["rows"]},
                    "FINAL_IPA_R17_FORMAL_SCORE_JOIN")
        elif ipa.scoring_generation(registration)=="r35":
            import r35_g2
            require(evidence["r35_binding"]["source_registration_sha256"] == plan["source_plan_sha256"],
                    "R35_FORMAL_SOURCE_REGISTRATION_JOIN")
            binding=ipa.verify_r13_score_binding(evidence,registration)
            names={"ANONYMOUS.json":"anonymous_sha256", "MANIFEST.json":"source_manifest_sha256",
                   "SCORING_COMPLETED.json":"completion_sha256"}
            scored={name:read_member(root,"scoring/r35/"+name,binding[key]) for name,key in names.items()}
            r35_g2.verify_anonymous(scored,evidence,registration)
    by_pcm = ipa.verify_formal(evidence, rows, registration)
    pins = registration["native_acquisition"]["formal96"]
    journal = {key: json.loads(read_member(root, path, pins[key]), object_pairs_hook=unique_pairs)
               for key, path in ipa.FORMAL_JOURNAL_FILES.items()}
    ipa.verify_formal_sources(journal["plan_sha256"], journal["seal_sha256"], by_pcm, rows,
                              corpus["source_groups"], registration)
    for row in rows:
        require(row["generation_status"] == "success", "FINAL_IPA_FULL_96_GENERATED")
        verify_pcm(row, root)
    verify_native_observers(root, by_pcm)
    per_candidate = {}
    for candidate in CANDIDATES:
        decisions = []
        for row in rows:
            packet = by_pcm[row["pcm_sha256"]]
            role = row["role"]
            common = {
                "id": row["id"],
                **{key: row[key] for key in SOURCE_KEYS},
                **{key: row[key] for key in ("cell_id", "requested_text", "requested_class", "kind",
                                              "length_scale", "raw_phonemes", "pronunciation_hypothesis")},
                "request_sha256": row["request_sha256"],
                "base_wav_sha256": row.get("base_wav_sha256"),
                "pcm_path": row["pcm_path"],
                "wav_path": row["wav_path"],
                "candidate_id": "hey-vosen-v7" if candidate == "VOSEN" else "hey-mero-v7",
                "candidate": candidate,
                "human_gold": False,
                "final_native_pronunciation_verified": False,
                "independent_real_evaluation_allowed": False,
            }
            tier, label, reason, observed = ipa.decision(row["cell_id"], candidate, packet)
            decisions.append({
                **common,
                "source_receipt_sha256": row.get("source_receipt_sha256"),
                "actual_phonemes": row.get("actual_phonemes"),
                "actual_phoneme_ids": row.get("actual_phoneme_ids"),
                "generation_status": row["generation_status"],
                "source_generation_status": row["generation_status"],
                "pcm_sha256": row["pcm_sha256"],
                "wav_sha256": row["wav_sha256"],
                "pcm_samples": row["pcm_samples"],
                "research_class": label,
                "tier": tier,
                "disposition": "UNKNOWN" if tier == "unknown" else tier.upper() + "_RESEARCH",
                "reason": reason,
                "observed_phrase": observed,
                "label_kind": "synthetic_" + tier + "_machine_research",
                "evidence_refs": packet["receipt_sha256"],
                "calibration_sealed": False,
                "locked_test_sealed": False,
            })
        supported = defaultdict(lambda: Counter())
        positive_bases = defaultdict(set)
        for item in decisions:
            if item["tier"] == "silver":
                group = item["source_group_id"]
                supported[group][str(item["research_class"])] += 1
                if item["research_class"] == 1 and item.get("base_wav_sha256"):
                    positive_bases[group].add(item["base_wav_sha256"])
        balanced = set()
        for group_id, counts in supported.items():
            if counts["1"] >= 2 and counts["0"] >= 4 and len(positive_bases[group_id]) >= 2:
                balanced.add(group_id)
        balanced_counts = Counter(groups[group_id]["role"] for group_id in balanced)
        snapshot = all(balanced_counts[role] >= plan["source_role_counts"][role]
                       for role in open_roles)
        for item in decisions:
            eligible = item["source_group_id"] in balanced and item["tier"] == "silver"
            item.update(
                balanced_source_group=item["source_group_id"] in balanced,
                training_eligible=eligible and item["role"] == "train",
                optimizer_allowed=False,
                training_class=item["research_class"] if eligible and item["role"] == "train" else None,
                training_weight={"silver": 1.0}.get(item["tier"], 0.0)
                    if eligible and item["role"] == "train" else 0.0,
                calibration_sealed=item["role"] == "calibration",
                locked_test_sealed=item["role"] == "locked-test",
            )
        phrase = "Hey Vosen" if candidate == "VOSEN" else "Hey Mero"
        phrase_ipa = "/heɪ ˈvoʊ.sən/" if candidate == "VOSEN" else "/heɪ ˈmɛroʊ/"
        tokens = ["HEY", "VOH", "SEN"] if candidate == "VOSEN" else ["HEY", "MEH", "ROH"]
        manifest = {
            "schema": "english-kws-dual-track-v7-candidate-manifest-v1",
            "candidate_id": "hey-vosen-v7" if candidate == "VOSEN" else "hey-mero-v7",
            "candidate": candidate,
            "phrase": phrase,
            "locale": "en-US",
            "ipa": phrase_ipa,
            "ctc_tokens": tokens,
            "ctc_token_ids": [1, 2, 3],
            "source_plan_sha256": plan["source_plan_sha256"],
            "final_ipa": registration,
            "source_group_roles": sorted(groups.values(), key=lambda group: group["source_group_id"]),
            "split_counts": dict(plan["source_role_counts"]),
            "minimum_balanced_groups_per_role": {role: plan["source_role_counts"][role]
                                                   for role in open_roles},
            "admission_open_roles": list(open_roles),
            "balanced_groups_by_role": {role: balanced_counts[role] for role in ROLES},
            "minimum_positive_rows_per_group": 2,
            "minimum_negative_rows_per_group": 4,
            "training_snapshot_allowed": snapshot,
            "optimizer_allowed": False,
            "calibration_sealed": "calibration" not in open_roles,
            "locked_test_sealed_from_training_and_mining": "locked-test" not in open_roles,
            "rows": decisions,
            "tier_counts": dict(sorted(Counter(item["tier"] for item in decisions).items())),
            "opened_role_tier_counts": {
                role: dict(sorted(Counter(item["tier"] for item in decisions
                                           if item["role"] == role).items()))
                for role in open_roles
            },
            "human_gold": False,
            "independent_real_quality_claims_allowed": False,
            "physical_ssc305_claims_allowed": False,
            "unknown_is_background": False,
        }
        per_candidate[candidate] = {
            "manifest": manifest,
            "manifest_sha256": sha(canonical(manifest)),
            "training_snapshot_allowed": snapshot,
            "balanced_groups_by_role": {role: balanced_counts[role] for role in ROLES},
            "tier_counts": dict(sorted(Counter(item["tier"] for item in decisions).items())),
            "opened_role_tier_counts": manifest["opened_role_tier_counts"],
            "eligible_train_rows": sum(item["training_eligible"] for item in decisions),
        }
    summary = {
        "schema": SCHEMA,
        "rule_id": RULES["rule_id"],
        "rules_sha256": RULES_SHA256,
        "source_plan_sha256": plan["source_plan_sha256"],
            "final_ipa": registration,
        "source_run": corpus.get("run"),
        "corpus_sha256": sha(canonical(corpus)),
        "evidence_sha256": sha(canonical(evidence)),
        "opened_roles": list(open_roles),
        "calibration_pcm_opened": "calibration" in open_roles,
        "locked_test_pcm_opened": "locked-test" in open_roles,
        "candidate_results": {
            candidate: {key: value for key, value in result.items() if key != "manifest"}
            for candidate, result in per_candidate.items()
        },
        "data_admitted": all(result["training_snapshot_allowed"] for result in per_candidate.values()),
        "training_authorized": False,
        "optimizer_updates": 0,
        "kws_model_forwards": 0,
        "human_gold": False,
        "independent_real_quality_claims_allowed": False,
        "physical_ssc305_claims_allowed": False,
        "locked_test_opened_for_training_or_mining": False,
        "unknown_is_background": False,
    }
    return {"summary": summary, "candidate_manifests": {
        candidate: value["manifest"] for candidate, value in per_candidate.items()
    }}


def observer_paths(provider, row_id):
    prefix = "observations/" + provider + "/" + row_id
    paths = [prefix + ext for ext in (".started.json", ".returned.json", ".capture.json")]
    if provider == "phoneme":
        paths.append(prefix + ".f32")
    return paths


def verify_native_observers(root, by_pcm):
    for provider in ipa.PROVIDERS:
        sealed_path = Path(root) / "observations" / provider / "sealed.json"
        require(not sealed_path.is_symlink() and sealed_path.is_file(), "FINAL_IPA_NATIVE_SEAL_REQUIRED")
        seal = json.loads(sealed_path.read_bytes(), object_pairs_hook=unique_pairs)
        expected = {r["id"]: {"id": r["id"], "input": pcm, "capture": r["receipt_sha256"][provider]}
                    for pcm, r in by_pcm.items()}
        require(isinstance(seal.get("rows"), list) and len(seal["rows"]) == len(expected)
                and {r["id"]: r for r in seal["rows"]} == expected, "FINAL_IPA_NATIVE_ROSTER_SEAL")
        for pcm, row in by_pcm.items():
            start, returned, capture_path, *logits = observer_paths(provider, row["id"])
            for name, fields in ((start, {"input": pcm, "attempts": 1}),
                                 (returned, {"input": pcm, "native_return": True})):
                path = Path(root) / name
                require(not path.is_symlink() and path.is_file(), "FINAL_IPA_NATIVE_CALL_LOG")
                item = json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)
                require(canonical(item) == canonical(fields), "FINAL_IPA_NATIVE_CALL_LOG")
            raw = read_member(root, capture_path, row["receipt_sha256"][provider])
            capture = json.loads(raw, object_pairs_hook=unique_pairs)
            require(capture.get("input") == pcm, "FINAL_IPA_NATIVE_CAPTURE_PCM")
            if provider == "phoneme":
                raw_logits = read_member(root, logits[0], capture.get("logits_sha256"))
                require(len(raw_logits) > 0 and len(raw_logits) % 4 == 0
                        and isinstance(capture.get("tokens"), list)
                        and isinstance(capture.get("frame_ids"), list) and capture["frame_ids"],
                        "FINAL_IPA_NATIVE_PHONE_OUTPUT")
            else:
                require(isinstance(capture.get("transcript"), str), "FINAL_IPA_NATIVE_ASR_OUTPUT")
