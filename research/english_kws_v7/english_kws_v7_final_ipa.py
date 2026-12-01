"""Validate sealed final-IPA producer output before research training.

Digests of JSON objects are calculated on canonical UTF-8 bytes. Native
captures, the registry, and optimizer input files are pinned by raw byte hash.
"""
from collections import defaultdict
import hashlib
import json
import re


REGISTRY_SHA256 = "949cf70e9d2ff67de74258bda934eb9f1c404915b2fa9059b65e156b5d93a6dd"
SCORER_SHA256 = "4c72baa1d293de5b673b9383fca46efa62fe742dacb8bbda4f8570fd827f7b7f"
NAMED = {"MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z"}
TARGETS = {"MERO", "VOSEN"}
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
GATES = {"scorer_blind": 144, "voxcpm_targets": 8, "voxcpm_nears": 22,
         "voxcpm_confirmation": 32}
NATIVE_SIZES = {"voxcpm_targets": (8, 8), "voxcpm_nears": (22, 22),
                "voxcpm_confirmation": (32, 32), "formal96": (80, 96)}
NATIVE_DIGESTS = ("plan_sha256", "seal_sha256")
IDENTITY = ("protocol_sha256", "scorer_sha256", "thresholds_sha256")
OPEN_PHRASES = {"hello": "HELLO_THERE", "morning": "GOOD_MORNING"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) and value != "0" * 64


def pins(registration):
    keys = {*IDENTITY, "gates", "native_acquisition", "formal_batch_id", "formal_evidence_sha256", "model_gguf_sha256", "source_lineage_sha256"}
    require(isinstance(registration, dict) and set(registration) == keys
            and registration["protocol_sha256"] == REGISTRY_SHA256
            and registration["scorer_sha256"] == SCORER_SHA256
            and all(is_digest(registration[k]) for k in (*IDENTITY, "formal_evidence_sha256", "model_gguf_sha256", "source_lineage_sha256"))
            and isinstance(registration["formal_batch_id"], str) and registration["formal_batch_id"]
            and isinstance(registration["gates"], dict) and set(registration["gates"]) == set(GATES)
            and all(is_digest(v) for v in registration["gates"].values()), "FINAL_IPA_REGISTERED_PINS")
    native = registration["native_acquisition"]
    require(isinstance(native, dict) and set(native) == set(NATIVE_SIZES), "FINAL_IPA_NATIVE_ROLE_PINS")
    for role, pair in native.items():
        require(isinstance(pair, dict) and set(pair) == set(NATIVE_DIGESTS)
                and all(is_digest(pair[k]) for k in NATIVE_DIGESTS), "FINAL_IPA_NATIVE_PINS:" + role)
    for key in NATIVE_DIGESTS:
        require(len({pair[key] for pair in native.values()}) == len(native), "FINAL_IPA_REUSED_NATIVE_BATCH")
    return registration


def integer(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def verify_native_acquisition(packet, registration):
    role = packet["role"]
    binding = packet.get("native_acquisition")
    mothers, rows = NATIVE_SIZES[role]
    require(isinstance(binding, dict) and binding.get("schema") == "voxcpm-native-binding-v1"
            and binding.get("role") == role and binding.get("batch_id") == packet["batch_id"]
            and binding.get("gguf_sha256") == registration["model_gguf_sha256"]
            and integer(binding.get("mothers"), mothers, mothers) and integer(binding.get("rows"), rows, rows)
            and all(binding.get(k) == registration["native_acquisition"][role][k] for k in NATIVE_DIGESTS),
            "FINAL_IPA_NATIVE_ACQUISITION:" + role)


def verify_gates(gates, registration):
    pins(registration)
    require(isinstance(gates, dict) and set(gates) == set(GATES), "FINAL_IPA_GATE_ROSTER")
    batch_ids = {registration["formal_batch_id"]}
    for role, size in GATES.items():
        gate = gates[role]
        require(isinstance(gate, dict) and digest(gate) == registration["gates"][role]
                and gate.get("schema") == "kws-final-ipa-gate-v1" and gate.get("role") == role
                and all(gate.get(k) == registration[k] for k in IDENTITY)
                and isinstance(gate.get("batch_id"), str) and gate["batch_id"]
                and gate["batch_id"] not in batch_ids and is_digest(gate.get("evidence_sha256"))
                and is_digest(gate.get("design_sha256")) and gate.get("passed") is True
                and integer(gate.get("planned_rows"), size, size)
                and integer(gate.get("receipt_count"), 4 * size, 4 * size), "FINAL_IPA_GATE_BINDING:" + role)
        if role in NATIVE_SIZES:
            verify_native_acquisition(gate, registration)
        batch_ids.add(gate["batch_id"])
        counts = gate["counts"]
        if role in ("voxcpm_targets", "voxcpm_nears"):
            expected = 4 if role == "voxcpm_targets" else 12
            require(integer(counts.get("explicit_supported"), expected, expected)
                    and integer(counts.get("explicit_target_false_accepts"), 0, 0)
                    and integer(counts.get("spelling_supported"), 0, size - expected),
                    "FINAL_IPA_INPUT_CONTROL_COUNTS")
            continue
        own = counts.get("own_supported")
        engines = counts.get("by_engine")
        fa = counts.get("target_false_accepts")
        require(isinstance(own, dict) and set(own) == NAMED
                and isinstance(fa, dict) and set(fa) == TARGETS and all(integer(v, 0, 0) for v in fa.values())
                and isinstance(engines, dict) and len(engines) == (2 if role == "scorer_blind" else 1),
                "FINAL_IPA_NAMED_COUNT_ROSTER")
        for label in NAMED:
            lower, upper = (4, 6) if role == "scorer_blind" else ((6, 6) if label in TARGETS else (2, 2))
            total = 0
            for by_label in engines.values():
                require(isinstance(by_label, dict) and set(by_label) == NAMED
                        and integer(by_label[label], lower, upper), "FINAL_IPA_ENGINE_COVERAGE")
                total += by_label[label]
            require(integer(own[label], 10 if role == "scorer_blind" else lower,
                            12 if role == "scorer_blind" else upper) and own[label] == total,
                    "FINAL_IPA_OWN_SUPPORT")


def condition(cell):
    return "OPEN_PLAIN" if cell in OPEN_PHRASES else (
        cell.split("-")[0].upper() if cell.startswith(("vosen-", "mero-")) else cell.replace("-", "_").upper())


def verify_formal(evidence, rows, registration):
    pins(registration)
    require(isinstance(evidence, dict) and digest(evidence) == registration["formal_evidence_sha256"]
            and evidence.get("schema") == "kws-final-ipa-evidence-v1" and evidence.get("role") == "formal96"
            and evidence.get("batch_id") == registration["formal_batch_id"]
            and all(evidence.get(k) == registration[k] for k in IDENTITY), "FINAL_IPA_FORMAL_BATCH")
    verify_native_acquisition(evidence, registration)
    observed = evidence.get("rows")
    require(isinstance(observed, list) and len(observed) == len(rows) == 96
            and digest(observed) == evidence.get("rows_sha256"), "FINAL_IPA_FORMAL_ROWS_DIGEST")
    by_pcm = {item["pcm_sha256"]: item for item in observed}
    require(len(by_pcm) == 96 and len({item["id"] for item in observed}) == 96
            and all(isinstance(item["id"], str) and re.fullmatch("[a-f0-9]{32}", item["id"]) for item in observed)
            and len({r["pcm_sha256"] for r in rows}) == 96
            and set(by_pcm) == {row["pcm_sha256"] for row in rows}, "FINAL_IPA_EXACT_PCM_JOIN")
    receipts = set()
    for row in rows:
        item = by_pcm[row["pcm_sha256"]]
        expected = condition(row["cell_id"])
        require(is_digest(row["pcm_sha256"]) and item.get("condition_id") == expected
                and item.get("acoustic_id") in NAMED | {"OTHER", "UNKNOWN"}
                and "open_condition_id" in item and item["open_condition_id"] in (
                    None, "OPEN_PLAIN", "OPEN_HEY", "HEY", "PARTIAL", "HELLO_THERE", "GOOD_MORNING")
                and (item["acoustic_id"] == "OTHER" or item["open_condition_id"] is None),
                "FINAL_IPA_FORMAL_CONDITION")
        hashes = item.get("receipt_sha256")
        require(isinstance(hashes, dict) and set(hashes) == set(PROVIDERS)
                and all(is_digest(x) for x in hashes.values()), "FINAL_IPA_FOUR_CAPTURES")
        # Identical ASR transcript captures can be byte-identical across providers
        # for the same PCM. Their provider-specific seals authenticate them.
        for provider in PROVIDERS:
            identity = (provider, hashes[provider])
            require(identity not in receipts, "FINAL_IPA_REUSED_RECEIPT")
            receipts.add(identity)
    return by_pcm


# Exact effective text from the native explicit-token arm, including stress and punctuation.
FORMAL_INPUT = {
    "MERO": "{HH EY1} {M EH1 R OW0}.", "VOSEN": "{HH EY1} {V OW1 S AH0 N}.",
    "NERO": "{HH EY1} {N EH1 R OW0}.", "MEMO": "{HH EY1} {M EH1 M OW0}.",
    "BOSEN_S": "{HH EY1} {B OW1 S AH0 N}.", "BOSEN_Z": "{HH EY1} {B OW1 Z AH0 N}.",
    "hello": "Hello there.", "morning": "Good morning.",
}
FORMAL_JOURNAL_FILES = {"plan_sha256": "native/formal96/PLAN.json", "seal_sha256": "native/formal96/SEALED.json"}


def verify_formal_sources(plan, seal, observations, rows, groups, registration):
    """Join each observed PCM to its independently pinned native mother and corpus source."""
    binding = registration["native_acquisition"]["formal96"]
    require(plan.get("schema") == "voxcpm-native-plan-v1" and seal.get("schema") == "voxcpm-native-seal-v1"
            and seal.get("plan_sha256") == binding["plan_sha256"] and plan.get("role") == "formal96"
            and plan.get("batch_id") == registration["formal_batch_id"]
            and plan.get("runtime", {}).get("gguf_sha256") == registration["model_gguf_sha256"],
            "FORMAL_NATIVE_PLAN_BINDING")
    ids = {item["id"] for item in observations.values()}
    mothers, sources = plan["mothers"], plan["sources"]
    require(len(ids) == 96 and set(plan["rows"]) == set(seal["rows"]) == ids
            and len(mothers) == 80 and set(mothers) == set(seal["mothers"])
            and all(re.fullmatch("[a-f0-9]{32}", parent) for parent in mothers)
            and len({m["mother_wav_sha256"] for m in seal["mothers"].values()}) == 80
            and set(sources) == {g["voice_family"] for g in groups} and len(sources) == 8,
            "FORMAL_NATIVE_SOURCE_UNIVERSE")
    verify_formal_lineage(groups, registration["source_lineage_sha256"])
    group_by_id = {g["source_group_id"]: g for g in groups}
    used = defaultdict(set)
    aliases = {}
    for row in rows:
        observed = observations[row["pcm_sha256"]]
        i, cell = observed["id"], row["cell_id"]
        derived = plan["rows"][i]
        parent = derived["parent_id"]
        require(parent in mothers and derived.get("crop_16k") is None, "FORMAL_NATIVE_MOTHER")
        mother, returned = mothers[parent], seal["mothers"][parent]
        family = mother["voice_family"]
        require(family in sources and row["source_group_id"] in group_by_id, "FORMAL_NATIVE_SOURCE_GROUP")
        source = sources[family]
        group = group_by_id[row["source_group_id"]]
        lineage = group["lineage"]
        speed = cell.split("-")[-1] if condition(cell) in TARGETS else "normal"
        text = FORMAL_INPUT[cell if cell in OPEN_PHRASES else condition(cell)]
        require(seal["rows"][i]["pcm_sha256"] == row["pcm_sha256"]
                and seal["rows"][i]["samples"] == row["pcm_samples"]
                and derived["speed"] == speed and mother["input_text"] == text,
                "FORMAL_NATIVE_PCM_CELL")
        require(source["source_group_id"] == group["source_group_id"]
                and source["role"] == group["role"] == row["role"]
                and family == group["voice_family"] == row["voice_family"]
                and source["origin"] == "synthetic"
                and mother["prompt_pcm_sha256"] == source["pcm_sha256"] == lineage["reference_pcm_sha256"]
                and mother["reference_wav_sha256"] == source["wav_sha256"]
                and source["engine_package_sha256"] == lineage["engine_package_sha256"]
                and returned["mother_wav_sha256"] == row["base_wav_sha256"] and is_digest(row["base_wav_sha256"]),
                "FORMAL_NATIVE_FAMILY_PARENT_JOIN")
        native = {"parent_id": parent, "mother_wav_sha256": returned["mother_wav_sha256"], "voice_family": family,
                  "role": source["role"], "source_group_id": source["source_group_id"], "speed": speed,
                  "input_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                  "reference_pcm_sha256": source["pcm_sha256"], "engine_package_sha256": source["engine_package_sha256"]}
        require(observed.get("native_source") == native, "FORMAL_NATIVE_EVIDENCE_SOURCE")
        alias = row.get("base_id")
        require(isinstance(alias, str) and alias and aliases.setdefault(alias, parent) == parent,
                "FORMAL_NATIVE_MOTHER_ALIAS")
        used[group["source_group_id"]].add(parent)
    require(len(aliases) == 80 and set(aliases.values()) == set(mothers) and
            all(len(used[g["source_group_id"]]) == 10 and used[g["source_group_id"]] == set(g["lineage"]["parent_ids"])
                for g in groups), "FORMAL_NATIVE_GROUP_MOTHERS")


def decision(cell, candidate, observation):
    acoustic = observation["acoustic_id"]
    if cell in OPEN_PHRASES:
        if acoustic == "OTHER" and observation["open_condition_id"] == OPEN_PHRASES[cell]:
            return "silver", 0, "REGISTERED_OPEN_UTTERANCE_SUPPORTED", acoustic
    elif acoustic == condition(cell):
        if acoustic == candidate:
            return "silver", 1, "REGISTERED_TARGET_SUPPORTED", acoustic
        if acoustic in TARGETS:
            return "silver", 0, "OTHER_BRAND_CROSS_TRIGGER_NEGATIVE", acoustic
        return "silver", 0, "REGISTERED_NEAR_SUPPORTED", acoustic
    return "unknown", None, "REQUESTED_PRONUNCIATION_UNSUPPORTED", acoustic


def verify_formal_lineage(groups, registry_hash):
    """Bind source identities, exact synthetic reference bytes and disjoint parents."""
    require(is_digest(registry_hash) and digest(groups) == registry_hash, "FORMAL_SOURCE_LINEAGE_HASH")
    parents = set()
    for group in groups:
        lineage = group.get("lineage")
        require(isinstance(lineage, dict) and lineage.get("reference_origin") == "synthetic"
                and is_digest(lineage.get("reference_pcm_sha256"))
                and is_digest(lineage.get("engine_package_sha256"))
                and isinstance(lineage.get("rights_ref"), str) and lineage["rights_ref"].strip()
                and isinstance(lineage.get("parent_ids"), list) and lineage["parent_ids"]
                and all(isinstance(p, str) and p.strip() for p in lineage["parent_ids"]),
                "FORMAL_SYNTHETIC_REFERENCE_LINEAGE")
        own = set(lineage["parent_ids"])
        require(len(own) == len(lineage["parent_ids"]) and parents.isdisjoint(own),
                "FORMAL_SHARED_OR_DUPLICATE_PARENT")
        parents.update(own)
    require(len({g["lineage"]["reference_pcm_sha256"] for g in groups}) == len(groups),
            "FORMAL_DISTINCT_SYNTHETIC_REFERENCES")
