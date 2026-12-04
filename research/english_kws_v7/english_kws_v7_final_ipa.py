"""Validate sealed final-IPA producer output before research training.

Digests of JSON objects are calculated on canonical UTF-8 bytes. Native
captures, the registry, and optimizer input files are pinned by raw byte hash.
"""
from collections import defaultdict
import hashlib
import json
import math
import re

import r35_entry


REGISTRY_SHA256 = "949cf70e9d2ff67de74258bda934eb9f1c404915b2fa9059b65e156b5d93a6dd"
SCORER_SHA256 = "4c72baa1d293de5b673b9383fca46efa62fe742dacb8bbda4f8570fd827f7b7f"
R13_SCORER_SHA256 = "06596f472ade5eef9527e7335558fe9d3116b435e873b136fd103997d3e7e916"
R13_SCORING_PROTOCOL_SHA256 = "991cc5da7c4b7de78548b02137ddd26513f9bab029bf27ff672da0f8fbfa7cac"
R16_SOURCE_PROTOCOL_SHA256 = "bc87af0c0ae659ee93b7a41842708d633d33552f3e6e9df41fbd9a693d9d95f7"
R13_SCORING_PROTOCOLS = frozenset((R13_SCORING_PROTOCOL_SHA256, R16_SOURCE_PROTOCOL_SHA256))
R17_SCORER_SHA256 = "ccbc4c64392814009219731f3c0234ed1a20af471183cfb3916fce40dd50f291"
R17_SCORING_PROTOCOL_SHA256 = "536974f7578873aa1179d021050b1d84233dac276d7d52e34727a70df839ffdf"
SCORING_ROUNDS = {
    R13_SCORING_PROTOCOL_SHA256: (R13_SCORER_SHA256, "96b9973268d39b41643045ee04b27ce01706251dc98d07b7f450093ac33f2e7e"),
    R16_SOURCE_PROTOCOL_SHA256: (R13_SCORER_SHA256, "e1e2e6511bcc6ea4675b8b767479da4efce02bdae4cfd14439e22440a47c6997"),
    R17_SCORING_PROTOCOL_SHA256: (R17_SCORER_SHA256, "c1c1b415613181fad624232ca756db258fa6b131db7d0612e09b308b4019124c"),
}
R13_WORKER_SHA256 = "e2b7ec0e5524d5e5dba21062f422f0c97140964808c30085d5f52b1611cb6382"
R13_G1_FILES = ("ADMISSION.json", "GATE.json", "THRESHOLDS.json", "ANONYMOUS.json",
                "DESIGN.json", "REGISTRATION.json", "MANIFEST.json")
R17_G1_FILES = (*R13_G1_FILES, "UPSTREAM_R13.json")
R13_UPSTREAM_CUTS_SHA256 = "3da38dae54f80892051814b3609448a652a6b7145e820e5b5be9303b0781ae42"
R17_SCORING_FILES = ("ANONYMOUS.json", "UPSTREAM_R13.json")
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


def native_scorer(registration):
    return registration.get("scorer_sha256") in (R13_SCORER_SHA256, R17_SCORER_SHA256, r35_entry.R35_MODEL)


def scorer_generation(scorer):
    if scorer == r35_entry.R35_MODEL:
        return "r35"
    require(scorer in (R13_SCORER_SHA256, R17_SCORER_SHA256), "FINAL_IPA_REGISTERED_SCORER")
    return "r17" if scorer == R17_SCORER_SHA256 else "r13"


def scoring_generation(registration):
    protocol = registration.get("scoring_protocol_sha256")
    if registration.get("scorer_sha256") == r35_entry.R35_MODEL:
        require(protocol in r35_entry.ROUNDS and r35_entry.ROUNDS[protocol]["model_sha256"] == r35_entry.R35_MODEL,
                "FINAL_IPA_REGISTERED_R35_ROUND")
        return "r35"
    require(protocol in SCORING_ROUNDS
            and registration.get("scorer_sha256") == SCORING_ROUNDS[protocol][0],
            "FINAL_IPA_REGISTERED_SCORING_ROUND")
    return scorer_generation(registration["scorer_sha256"])


def g1_files(registration):
    if scoring_generation(registration) == "r35":
        return r35_entry.FILES
    return R17_G1_FILES if scoring_generation(registration) == "r17" else R13_G1_FILES


def g1_directory(registration):
    return "g1/" + scoring_generation(registration)


def score_binding_key(registration):
    return scoring_generation(registration) + "_binding"


def pins(registration):
    keys = {*IDENTITY, "gates", "native_acquisition", "formal_batch_id", "formal_evidence_sha256", "model_gguf_sha256", "source_lineage_sha256"}
    require(isinstance(registration, dict), "FINAL_IPA_REGISTERED_PINS")
    r13 = native_scorer(registration)
    if r13:
        keys.update(("scoring_protocol_sha256", "g1_files"))
        names = g1_files(registration)
        files = registration.get("g1_files")
        require(isinstance(files, dict) and set(files) == set(names)
                and all(is_digest(value) for value in files.values())
                and files["THRESHOLDS.json"] == registration.get("thresholds_sha256"),
                "FINAL_IPA_R13_G1_FILES")
    require(set(registration) == keys
            and registration["protocol_sha256"] == REGISTRY_SHA256
            and (r13 or registration["scorer_sha256"] == SCORER_SHA256)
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


def scoring_identity(registration):
    """Keep the source experiment contract separate from the admitted scorer's protocol."""
    return {"protocol_sha256": registration.get("scoring_protocol_sha256", registration["protocol_sha256"]),
            "scorer_sha256": registration["scorer_sha256"],
            "thresholds_sha256": registration["thresholds_sha256"]}


def r13_gate_shape(gate, registration):
    """Read an exact native G1 gate, preserving both old and R17 file contracts."""
    if scoring_generation(registration) == "r35":
        r35_entry.verdict(gate, "scorer_blind", r35_entry.ROUNDS[registration["scoring_protocol_sha256"]]["study_id"])
        require(gate.get("r35_evidence", {}).get("score") == registration["g1_files"]["ANONYMOUS.json"],
                "FINAL_IPA_R35_G1_SCORE_BINDING")
        return
    files = registration["g1_files"]
    require("schema" not in gate and "evidence_sha256" not in gate
            and gate.get("anonymous_sha256") == files["ANONYMOUS.json"]
            and gate.get("design_sha256") == files["DESIGN.json"]
            and gate.get("source_manifest_sha256") == files["MANIFEST.json"]
            and gate.get("source_registration_sha256") == files["REGISTRATION.json"]
            and gate.get("worker_sha256") == R13_WORKER_SHA256
            and gate.get("target_non_target_denominator") == {k: 132 for k in TARGETS},
            "FINAL_IPA_R13_ORIGINAL_GATE")
    if scoring_generation(registration) == "r17":
        require(gate.get("upstream_anonymous_sha256") == files["UPSTREAM_R13.json"],
                "FINAL_IPA_R17_UPSTREAM_GATE")
    decisions, own = gate.get("decisions"), gate.get("counts", {}).get("own_supported", {})
    require(isinstance(decisions, dict) and set(decisions) <= NAMED | {"OTHER", "UNKNOWN"}
            and all(integer(v, 0, 144) for v in decisions.values()) and sum(decisions.values()) == 144
            and all(decisions.get(k, 0) >= own.get(k, 145) for k in NAMED)
            and all(decisions.get(k, 0) == own.get(k) for k in TARGETS),
            "FINAL_IPA_R13_G1_DECISIONS")


def verify_r13_score_binding(packet, registration):
    generation = scoring_generation(registration)
    if generation == "r35":
        import r35_g2
        return r35_g2.verify_score_binding(packet, registration)
    binding = packet.get(score_binding_key(registration))
    fields = {
                "schema", "source_protocol_sha256", "g1_admission_sha256", "anonymous_sha256",
                "source_manifest_sha256", "source_registration_sha256", "design_sha256", "worker_sha256"}
    if generation == "r17": fields.add("upstream_anonymous_sha256")
    require(isinstance(binding, dict) and set(binding) == fields
            and binding["schema"] == "kws-" + generation + "-final-ipa-score-binding-v1"
            and binding["source_protocol_sha256"] == REGISTRY_SHA256
            and binding["g1_admission_sha256"] == registration["g1_files"]["ADMISSION.json"]
            and binding["worker_sha256"] == R13_WORKER_SHA256
            and all(is_digest(binding[k]) for k in ("anonymous_sha256", "source_manifest_sha256",
                                                   "source_registration_sha256", "design_sha256"))
            and (packet["role"] == "formal96" or binding["design_sha256"] == packet["design_sha256"]),
            "FINAL_IPA_R13_SCORE_BINDING")
    if generation == "r17":
        require(is_digest(binding["upstream_anonymous_sha256"]), "FINAL_IPA_R17_UPSTREAM_BINDING")


def verify_r13_g1_files(blobs, gates, registration):
    """Read back bytes from the already cold-replayed, protected-main G1 intake.

    This is custody validation, not a replacement for intake13's neural replay or
    protected-main ancestry checks. The R13 producer runs that unchanged entry.
    """
    generation = scoring_generation(registration)
    if generation == "r35":
        import r35_g2
        return r35_g2.verify_g1_files(blobs, gates, registration)
    names = g1_files(registration)
    require(registration.get("protocol_sha256") == REGISTRY_SHA256
            and set(registration.get("g1_files", {})) == set(names)
            and registration["g1_files"]["THRESHOLDS.json"] == registration.get("thresholds_sha256"),
            "FINAL_IPA_R13_G1_IDENTITY")
    require(set(blobs) == set(names) and all(
        isinstance(blobs[k], bytes) and hashlib.sha256(blobs[k]).hexdigest() == registration["g1_files"][k]
        for k in names), "FINAL_IPA_R13_G1_RAW_BYTES")
    docs = {k: json.loads(v) for k, v in blobs.items()}
    gate, receipt, lock = (docs[k] for k in ("GATE.json", "ADMISSION.json", "THRESHOLDS.json"))
    require(gate == gates["scorer_blind"], "FINAL_IPA_R13_PUBLIC_GATE_BYTES")
    identity = scoring_identity(registration)
    require(receipt.get("schema") == "kws-" + generation + "-g1-admission-v1" and receipt.get("role") == "scorer_blind"
            and receipt.get("next_roles") == ["voxcpm_targets", "voxcpm_nears"]
            and receipt.get("gate_sha256") == registration["g1_files"]["GATE.json"]
            and all(receipt.get(k) == v for k, v in identity.items())
            and receipt.get("source_manifest_sha256") == gate["source_manifest_sha256"]
            and receipt.get("counts") == gate["counts"] and receipt.get("planned_rows") == 144
            and receipt.get("receipt_count") == 576 and receipt.get("training_authority") is False,
            "FINAL_IPA_R13_INTAKE_RECEIPT")
    refs = [receipt.get(k) for k in ("registration_ref", "calibration_ref", "blind_result_ref")]
    require(all(isinstance(v, str) and re.fullmatch(r"[a-f0-9]{40}:[^/].+", v)
                and ".." not in v.partition(":")[2].split("/") for v in refs)
            and len({v.split(":", 1)[0] for v in refs}) == 3, "FINAL_IPA_R13_PUBLIC_REFS")
    source, design, anonymous, manifest = (docs[k] for k in
        ("REGISTRATION.json", "DESIGN.json", "ANONYMOUS.json", "MANIFEST.json"))
    scoring_protocol = registration["scoring_protocol_sha256"]
    cuts = lock.get("thresholds")
    require(lock.get("schema") == "kws-contrast-pronunciation-" + generation + "-calibration-v1"
            and isinstance(cuts, dict) and set(cuts) == NAMED
            and all(type(v) in (int, float) and math.isfinite(v) for v in cuts.values())
            and lock.get("scorer") == registration["scorer_sha256"]
            and lock.get("protocol_sha256") == scoring_protocol
            and lock.get("source_registration_sha256") == gate["source_registration_sha256"]
            and source.get("protocol_sha256") == scoring_protocol
            and source.get("scorer_sha256") == registration["scorer_sha256"]
            and source.get("worker_sha256") == R13_WORKER_SHA256
            and source.get("training_authority") is False
            and source.get("preregistered", {}).get("scorer_blind", {}).get("design_sha256") == gate["design_sha256"]
            and source["preregistered"]["scorer_blind"].get("batch_id") == gate["batch_id"]
            and design.get("role") == "scorer_blind" and design.get("batch_id") == gate["batch_id"]
            and design.get("protocol_sha256") == scoring_protocol,
            "FINAL_IPA_R13_G1_COHORT")
    require(anonymous.get("schema") == "kws-contrast-pronunciation-" + generation + "-anonymous-v1"
            and anonymous.get("formal_gate_authority") is False and anonymous.get("training_authority") is False
            and anonymous.get("model_manifest_sha256") == registration["scorer_sha256"]
            and anonymous.get("manifest_sha256") == gate["source_manifest_sha256"]
            and anonymous.get("thresholds_sha256") == registration["thresholds_sha256"]
            and anonymous.get("threshold_source") == ("external-frozen-R17" if generation == "r17" else "external-frozen")
            and anonymous.get("n") == 144,
            "FINAL_IPA_R13_G1_ANONYMOUS")
    rows, scores, intents = manifest.get("rows", []), anonymous.get("rows", []), design.get("rows", [])
    require(len(rows) == len(scores) == len(intents) == 144
            and len({r["id"] for r in rows}) == len({r["pcm_sha256"] for r in rows}) == 144
            and {r["id"]: r["pcm_sha256"] for r in rows} == {r["id"]: r["pcm_sha256"] for r in scores}
            and {r["id"] for r in rows} == {r["id"] for r in intents}
            and {r["engine"] for r in intents} == set(gate["counts"]["by_engine"]),
            "FINAL_IPA_R13_G1_UNIVERSE")
    if generation == "r17":
        require(receipt.get("upstream_anonymous_sha256") == gate.get("upstream_anonymous_sha256")
                == registration["g1_files"]["UPSTREAM_R13.json"], "FINAL_IPA_R17_INTAKE_UPSTREAM")
        verify_r17_anonymous(blobs["ANONYMOUS.json"], blobs["UPSTREAM_R13.json"],
                             gate, registration, cuts)


def integer(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def verify_r17_anonymous(anonymous_bytes, upstream_bytes, binding, registration, cuts):
    """Verify retained score bytes and rejection-only custody after frozen neural readback.

    This does not replace formal17's English-tensor guard calculation or real
    intake. The producer runs those pinned routines before writing this binding.
    """
    require(scoring_generation(registration) == "r17"
            and hashlib.sha256(anonymous_bytes).hexdigest() == binding.get("anonymous_sha256")
            and hashlib.sha256(upstream_bytes).hexdigest() == binding.get("upstream_anonymous_sha256"),
            "FINAL_IPA_R17_SCORE_RAW_BYTES")
    final, original = json.loads(anonymous_bytes), json.loads(upstream_bytes)
    require(final.get("schema") == "kws-contrast-pronunciation-r17-anonymous-v1"
            and final.get("model_manifest_sha256") == R17_SCORER_SHA256
            and final.get("threshold_source") == "external-frozen-R17"
            and final.get("thresholds_sha256") == registration["thresholds_sha256"]
            and final.get("manifest_sha256") == binding.get("source_manifest_sha256")
            and final.get("formal_gate_authority") is False and final.get("training_authority") is False
            and final.get("upstream_model_sha256") == R13_SCORER_SHA256
            and final.get("upstream_scores_sha256") == binding["upstream_anonymous_sha256"]
            and final.get("upstream_scores_bytes") == len(upstream_bytes)
            and final.get("upstream_threshold_source") == original.get("threshold_source") == "development-R3"
            and final.get("upstream_thresholds_sha256") == original.get("thresholds_sha256") == R13_UPSTREAM_CUTS_SHA256
            and original.get("schema") == "kws-contrast-pronunciation-r13-anonymous-v1"
            and original.get("model_manifest_sha256") == R13_SCORER_SHA256
            and original.get("formal_gate_authority") is False and original.get("training_authority") is False,
            "FINAL_IPA_R17_UPSTREAM_IDENTITY")
    changed = {"schema", "model_manifest_sha256", "upstream_model_sha256", "thresholds_sha256", "threshold_source", "rows"}
    require(all(final.get(k) == v for k, v in original.items() if k not in changed),
            "FINAL_IPA_R17_ORIGINAL_HEADER")
    old = {r["id"]: r for r in original["rows"]}
    new = {r["id"]: r for r in final["rows"]}
    require(set(old) == set(new) and len(old) == len(new) == len(original["rows"]) == len(final["rows"])
            == final["n"] == original["n"] and set(cuts) == NAMED,
            "FINAL_IPA_R17_SCORE_UNIVERSE")
    for ident, prior in old.items():
        row = new[ident]
        changed = {"decision", "research_decision", "cut_outcomes"}
        witness = row.get("r17", {})
        rejects = witness.get("rejects", {})
        require(set(row) == set(prior) | {"r17"}
                and all(row[k] == value for k, value in prior.items() if k not in changed)
                and witness.get("upstream_r13_decision") == prior.get("research_decision")
                and witness.get("upstream_r13_cut_outcomes") == prior.get("cut_outcomes")
                and set(rejects) == {"MERO", "VOSEN", "VOZEN"}
                and all(type(v) is bool for v in rejects.values())
                and len(prior["cut_outcomes"]) == 2
                and row["cut_outcomes"] == ["UNKNOWN" if rejects.get(value, False) else value
                                            for value in prior["cut_outcomes"]],
                "FINAL_IPA_R17_ORIGINAL_ROW_AND_REJECTION")
        winner, opened = row.get("winner"), row.get("open_id")
        if winner is None or opened is not None:
            decision = "OTHER" if opened is not None else "UNKNOWN"
            require(row["cut_outcomes"] == [decision, decision], "FINAL_IPA_R17_OPEN_PATH")
        else:
            require(winner in NAMED and type(row.get("eligible")) is bool
                    and type(row.get("margin")) in (int, float) and math.isfinite(row["margin"]),
                    "FINAL_IPA_R17_NUMERIC_PATH")
            decision = row["cut_outcomes"][int(row["eligible"] and row["margin"] >= cuts[winner])]
        require(row.get("decision") == row.get("research_decision") == decision,
                "FINAL_IPA_R17_FROZEN_CUT_DECISION")
    return final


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
        r13 = native_scorer(registration)
        native_g1 = r13 and role == "scorer_blind"
        require(isinstance(gate, dict) and digest(gate) == registration["gates"][role]
                and (native_g1 or gate.get("schema") == "kws-final-ipa-gate-v1") and gate.get("role") == role
                and all(gate.get(k) == v for k, v in scoring_identity(registration).items())
                and isinstance(gate.get("batch_id"), str) and gate["batch_id"]
                and gate["batch_id"] not in batch_ids and (native_g1 or is_digest(gate.get("evidence_sha256")))
                and is_digest(gate.get("design_sha256")) and gate.get("passed") is True
                and integer(gate.get("planned_rows"), size, size)
                and integer(gate.get("receipt_count"), 4 * size, 4 * size), "FINAL_IPA_GATE_BINDING:" + role)
        if native_g1:
            r13_gate_shape(gate, registration)
        elif r13:
            verify_r13_score_binding(gate, registration)
        if role in NATIVE_SIZES:
            verify_native_acquisition(gate, registration)
        batch_ids.add(gate["batch_id"])
        verify_gate_counts(gate)


def verify_gate_counts(gate):
    role = gate["role"]
    size = GATES[role]
    counts = gate["counts"]
    if role in ("voxcpm_targets", "voxcpm_nears"):
        expected = 4 if role == "voxcpm_targets" else 12
        require(integer(counts.get("explicit_supported"), expected, expected)
                and integer(counts.get("explicit_target_false_accepts"), 0, 0)
                and integer(counts.get("spelling_supported"), 0, size - expected),
                "FINAL_IPA_INPUT_CONTROL_COUNTS")
        return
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
            and all(evidence.get(k) == v for k, v in scoring_identity(registration).items()), "FINAL_IPA_FORMAL_BATCH")
    if native_scorer(registration):
        verify_r13_score_binding(evidence, registration)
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
