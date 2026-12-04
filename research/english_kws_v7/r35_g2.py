"""Run frozen R35 on G2/formal96 without substituting R13 scores or open labels.

The historical G1 runner and protocol remain immutable. This consumer binds a
new G2 execution to an actual admitted G1 and a protected source registration.
Only named acoustic support is projected; an R35 OTHER is UNKNOWN to training.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil
import sys
import wave
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import english_kws_v7_final_ipa as ipa
import r35_entry as entry
from r35_formal import common as formal
from r35_formal import verify_g1 as frozen_verify
from r35_formal.verify_g1 import roster, npy, floats, argmax
from r35_formal.common import FREEZE, READOUT, CUTS, NAMES, runtime_spec, check_runtime, regular, table, fixed_prediction

need, sha, read, write = entry.need, entry.sha, entry.read, entry.write
ROLES = {"voxcpm_targets": 8, "voxcpm_nears": 22, "voxcpm_confirmation": 32, "formal96": 96}
ROOT = HERE.parents[1]
CODE_FILES = (
    "research/english_kws_v7/r35_g2.py", "research/english_kws_v7/r35_g2_run.py",
    "research/english_kws_v7/r35_g2_observe.py", "research/english_kws_v7/r35_entry.py",
    "research/english_kws_v7/english_kws_v7_final_ipa.py",
    "research/english_kws_v7/english_kws_v7_r13_bridge.py",
    "research/english_kws_v7/english_kws_v7_voxcpm_prepare.py",
    "research/english_kws_v7/english_kws_v7_voxcpm_packet.py",
    "training/english_kws_dual_track_v7_silver.py",
    "automation/english_kws_dual_track_v7_admit.py",
    "research/english_kws_v7/r35_formal/common.py",
    "research/english_kws_v7/r35_formal/verify_g1.py",
)
FROZEN_CORE_FILES = {
    "common.py": "99f017345b103826138a681da0c7494697dce4bf3075901569e44c0caa481272",
    "verify_g1.py": "527d9adfa09d4131dde93d92d1530e5dae04e35a9144a0c25fe8334f1b43d736"}
SCORING_FILES = ("ANONYMOUS.json", "MANIFEST.json", "SCORING_COMPLETED.json")


def code_pins():
    return {name: sha(ROOT / name) for name in CODE_FILES}


def validate_registration(registration):
    # R40 has its own validator; G2 still reuses these immutable, generic R35
    # numeric/observer readers. Their bytes must remain bound across rounds.
    for name, expected in FROZEN_CORE_FILES.items():
        need(sha(HERE / "r35_formal" / name) == expected, "R35_G2_FROZEN_CORE:" + name)
    need(ipa.scoring_generation(registration) == "r35"
         and registration.get("g2_code_pins") == code_pins()
         and registration.get("observer_launcher_sha256") == sha(HERE / "r35_g2_observe.py")
         and registration.get("scoring_runner_sha256") == sha(HERE / "r35_g2_run.py")
         and type(registration.get("source_calls_at_preparation")) is int
         and registration["source_calls_at_preparation"] == 0
         and registration.get("training_authority") is False,
         "R35_G2_REGISTERED_EXECUTABLES")


def verify_g1_files(blobs, gates, registration):
    pins = registration["g1_files"]
    protocol_pin = registration["scoring_protocol_sha256"]
    need(protocol_pin in entry.ROUNDS and pins.get("PROTOCOL.json") == protocol_pin
         and pins.get("MODEL.json") == registration["scorer_sha256"]
         and pins.get("THRESHOLDS.json") == registration["thresholds_sha256"], "R35_G2_G1_PIN_JOIN")
    trust = entry.ROUNDS[protocol_pin]
    envelope = dict(schema="kws-r35-final-ipa-entry-v1", study_id=trust["study_id"], files=pins,
                    intake_sha256=trust["verification_files"]["intake_g1.py"], training_authority=False)
    docs = entry.verify_blobs(blobs, envelope)
    need(docs["GATE.json"] == gates["scorer_blind"], "R35_G2_ORIGINAL_G1_VERDICT")
    return docs


def verify_public_registration(a, registration, g1):
    """R35 public commitments have their own schemas; never parse them as R13."""
    validate_registration(registration)
    need(entry.verify_public(a.entry, a.repo, registration["g1_entry_sha256"]) == g1,
         "R35_G2_PUBLIC_G1_IDENTITY")
    receipt = read(a.entry / "ADMISSION.json")
    before = entry.ref_parts(receipt["blind_result_ref"])[0]
    after = entry.ref_parts(a.source_registration_ref)[0]
    need(before != after, "R35_G2_SOURCE_FOLLOWS_G1")
    entry.git(a.repo, "merge-base", "--is-ancestor", before, after)
    return registration, g1


def manifest_rows(value, size):
    # The frozen VoxCPM journal seals exactly {"rows": [...]}, unlike R37 G1.
    # Consume those original bytes directly; adding a new envelope breaks custody.
    need(isinstance(value, dict) and set(value) == {"rows"}, "R35_G2_NATIVE_MANIFEST_SCHEMA")
    rows = entry.rows(value["rows"], size, "R35_G2_NATIVE_MANIFEST_ROWS")
    need(len({r["pcm_sha256"] for r in rows.values()}) == size, "R35_G2_UNIQUE_PCM")
    for row in rows.values():
        need(set(row) == {"id", "samples", "wav_sha256", "pcm_sha256"}
             and entry.is_hash(row["wav_sha256"]) and entry.is_hash(row["pcm_sha256"])
             and type(row["samples"]) is int and 400 <= row["samples"] <= 192000,
             "R35_G2_NATIVE_ROW_GEOMETRY")
    return list(rows.values())


def anonymous_manifest(path, expected, size):
    need(sha(path) == expected, "R35_G2_ANONYMOUS_MANIFEST_SHA")
    rows = manifest_rows(read(path), size)
    need(path.name == "manifest.json" and {p.name for p in path.parent.iterdir()}
         == {"manifest.json", *(r["id"] + ".wav" for r in rows)}, "R35_G2_ANONYMOUS_WAV_ONLY_DIRECTORY")
    for row in rows:
        wav = path.parent / (row["id"] + ".wav")
        need(sha(wav) == row["wav_sha256"], "R35_G2_WAV_BYTES")
        with wave.open(str(wav)) as stream:
            need(stream.getparams()[:4] == (1, 2, 16000, row["samples"])
                 and stream.getcomptype() == "NONE", "R35_G2_WAV_FORMAT")
            pcm = stream.readframes(row["samples"])
        need(len(pcm) == 2 * row["samples"] and hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"],
             "R35_G2_PCM_BYTES")
    return rows


def execution_context(a):
    """Authenticate a role without opening the current intended-label design."""
    import english_kws_v7_r13_bridge as bridge
    registration, g1 = bridge.source_registration(a)
    need(ipa.scoring_generation(g1) == "r35" and a.role in ROLES, "R35_G2_EXACT_ROLE")
    validate_registration(registration)
    bridge.previous_gates(a, registration, g1, a.role)
    planned = registration["preregistered"][a.role]
    need(planned["planned"] == ROLES[a.role] and planned["mothers"] == ipa.NATIVE_SIZES[a.role][0],
         "R35_G2_COMPLETE_REGISTERED_DENOMINATOR")
    need(a.stage.resolve() == a.manifest.parents[2].resolve() and a.stage.name == a.role,
         "R35_G2_ROLE_DIRECTORY")
    rows = anonymous_manifest(a.manifest, a.manifest_sha256, ROLES[a.role])
    seal_path = a.native_journal / "SEALED.json"
    need(sha(seal_path) == registration["native_acquisitions"][a.role]["seal_sha256"],
         "R35_G2_NATIVE_SEAL")
    seal = read(seal_path)
    need(seal.get("plan_sha256") == planned["native_plan_sha256"]
         and {r["id"]: r["pcm_sha256"] for r in rows}
             == {ident: row["pcm_sha256"] for ident, row in seal["rows"].items()},
         "R35_G2_ANONYMOUS_ACQUIRED_PCM_JOIN")
    protocol = entry.registered_protocol(a.entry / "PROTOCOL.json", g1["scoring_protocol_sha256"],
                                        getattr(a, "candidate", None))
    return registration, g1, protocol, rows


def claim_attempt(a, component, registration):
    """Changing an output path or later source registration cannot retry a role."""
    planned = registration["preregistered"][a.role]
    identity = dict(g1_entry_sha256=registration["g1_entry_sha256"], role=a.role,
                    design_sha256=planned["design_sha256"], native_plan_sha256=planned["native_plan_sha256"],
                    component=component)
    ledger = a.entry.parent / "r35-g2-attempts"
    need(not any(p.is_symlink() for p in (ledger, *ledger.parents)), "R35_G2_REGULAR_LEDGER")
    ledger.mkdir(mode=0o700, exist_ok=True)
    attempt = ledger / ipa.digest(identity)
    attempt.mkdir(mode=0o700, exist_ok=False)
    write(attempt / "STARTED.json", dict(identity, source_registration_sha256=a.source_registration_sha256,
          manifest_sha256=a.manifest_sha256, output=str(a.output.resolve()), automatic_retry=False))
    return attempt


def runtime_receipt(folder, kind, protocol, registration_sha, protocol_sha):
    expected = formal.runtime_spec(protocol, kind)
    reg, loaded, done = (read(folder / name) for name in ("registration.json", "model-loaded.json", "completed.json"))
    loaded_sha = sha(folder / "model-loaded.json")
    need(loaded.get("schema") == "kws-r35-g2-encoder-runtime-v1" and loaded.get("stage") == kind
         and loaded.get("protocol_sha256") == protocol_sha
         and loaded.get("source_registration_sha256") == registration_sha
         and loaded.get("runner_sha256") == sha(HERE / "r35_g2_run.py")
         and type(loaded.get("neural_audio_entries")) is int and loaded["neural_audio_entries"] == 0
         and loaded.get("runtime_observed_after_model_load") is True
         and done.get("model_loaded_sha256") == loaded_sha, "R35_G2_PRE_FORWARD_RUNTIME")
    for value in (reg.get("encoder_runtime"), loaded.get("requested_runtime"),
                  loaded.get("observed_runtime"), done.get("observed_runtime")):
        formal.check_runtime(value, expected)
    return loaded_sha


def prediction(value):
    need(isinstance(value, dict) and set(value) == {"prediction", "raw", "margin"}, "R35_G2_RAW_READOUT")
    actual = formal.fixed_prediction(value["raw"], value["margin"])
    need(value["prediction"] == actual, "R35_G2_STRICT_FIXED_CUT")
    return "UNKNOWN" if actual == "OTHER" else actual


def verify_score_binding(packet, registration):
    need(ipa.scoring_generation(registration) == "r35", "R35_G2_SCORER_IDENTITY")
    binding = packet.get("r35_binding")
    fields = {"schema", "source_protocol_sha256", "g1_admission_sha256", "anonymous_sha256",
              "source_manifest_sha256", "source_registration_sha256", "design_sha256", "worker_sha256",
              "completion_sha256", "runner_sha256", "observer_launcher_sha256"}
    need(isinstance(binding, dict) and set(binding) == fields
         and binding["schema"] == "kws-r35-final-ipa-score-binding-v1"
         and binding["source_protocol_sha256"] == ipa.REGISTRY_SHA256
         and binding["g1_admission_sha256"] == registration["g1_files"]["ADMISSION.json"]
         and binding["worker_sha256"] == ipa.R13_WORKER_SHA256
         and binding["runner_sha256"] == sha(HERE / "r35_g2_run.py")
         and binding["observer_launcher_sha256"] == sha(HERE / "r35_g2_observe.py")
         and all(entry.is_hash(binding[k]) for k in fields - {"schema"})
         and binding["design_sha256"] == packet.get("design_sha256"),
         "R35_G2_SCORE_BINDING")
    return binding


def verify_anonymous(blobs, packet, registration):
    """Cold metadata readback used again by packet admission, with no model call."""
    binding = verify_score_binding(packet, registration)
    expected = {"ANONYMOUS.json": "anonymous_sha256", "MANIFEST.json": "source_manifest_sha256",
                "SCORING_COMPLETED.json": "completion_sha256"}
    need(set(blobs) == set(expected) and all(isinstance(raw, bytes)
         and entry.digest(raw) == binding[expected[name]] for name, raw in blobs.items()), "R35_G2_SCORING_BYTES")
    anonymous, manifest, done = (entry.decode(blobs[name]) for name in SCORING_FILES)
    role = packet["role"]
    need(role in ROLES, "R35_G2_EXACT_ROLE")
    size = ROLES[role]
    original = {r["id"]: r for r in manifest_rows(manifest, size)}
    measured = entry.rows(anonymous.get("rows"), size, "R35_G2_PREDICTION_ROWS")
    projected = entry.rows(packet.get("rows"), size, "R35_G2_PROJECTED_ROWS")
    need(set(original) == set(measured) == set(projected)
         and len({r["pcm_sha256"] for r in original.values()}) == size
         and anonymous.get("schema") == "kws-r35-g2-anonymous-v1"
         and anonymous.get("manifest_sha256") == binding["source_manifest_sha256"]
         and anonymous.get("model_manifest_sha256") == registration["scorer_sha256"]
         and anonymous.get("thresholds_sha256") == registration["thresholds_sha256"]
         and anonymous.get("training_authority") is False
         and anonymous.get("source_labels_opened") is False, "R35_G2_ANONYMOUS_IDENTITY")
    need(done.get("schema") == "kws-r35-g2-scoring-completed-v1" and done.get("role") == role
         and type(done.get("rows")) is int and done["rows"] == size
         and type(done.get("attempts")) is int and done["attempts"] == 1
         and done.get("manifest_sha256") == binding["source_manifest_sha256"]
         and done.get("anonymous_sha256") == binding["anonymous_sha256"]
         and done.get("source_registration_sha256") == binding["source_registration_sha256"]
         and done.get("runner_sha256") == binding["runner_sha256"]
         and done.get("observer_launcher_sha256") == binding["observer_launcher_sha256"]
         and done.get("model_manifest_sha256") == registration["scorer_sha256"]
         and done.get("thresholds_sha256") == registration["thresholds_sha256"]
         and done.get("training_authority") is False, "R35_G2_COMPLETION_IDENTITY")
    for section, roster in (("observer_counts", ipa.PROVIDERS), ("scoring_counts", ("english", "native", "score"))):
        counts = done.get(section)
        need(isinstance(counts, dict) and set(counts) == set(roster), "R35_G2_COMPLETE_COMPONENT_ROSTER")
        for item in counts.values():
            need(isinstance(item, dict) and all(type(item.get(k)) is int and item[k] == size
                 for k in ("attempted", "returned", "completed")), "R35_G2_COMPLETE_COMPONENT_COUNTS")
    seals, scores = done.get("observer_seals"), done.get("scoring_evidence")
    need(isinstance(seals, dict) and set(seals) == set(ipa.PROVIDERS)
         and all(isinstance(item, dict) and set(item) == {"sealed_sha256", "completion_sha256"}
                 and all(entry.is_hash(v) for v in item.values()) for item in seals.values()),
         "R35_G2_ORIGINAL_OBSERVER_SEALS")
    need(isinstance(scores, dict) and set(scores) == {"english", "native", "score", "english_runtime", "native_runtime"}
         and all(entry.is_hash(v) for v in scores.values())
         and scores["score"] == binding["anonymous_sha256"], "R35_G2_ORIGINAL_ENCODER_SEALS")
    captures = {}
    for ident, source in original.items():
        row, projected_row = measured[ident], projected[ident]
        captures[ident] = projected_row.get("receipt_sha256")
        need(isinstance(captures[ident], dict) and set(captures[ident]) == set(ipa.PROVIDERS)
             and all(entry.is_hash(v) for v in captures[ident].values()), "R35_G2_FOUR_ORIGINAL_CAPTURES")
        need(row["pcm_sha256"] == projected_row["pcm_sha256"] == source["pcm_sha256"]
             and projected_row.get("acoustic_id") == prediction(row["result"])
             and projected_row.get("open_condition_id") is None, "R35_G2_NO_INVENTED_OPEN_LABEL")
    need(done.get("capture_receipts_sha256") == ipa.digest(captures), "R35_G2_ORIGINAL_CAPTURE_JOIN")
    return anonymous


def project(design, anonymous, captures, identity, design_sha256):
    need(entry.is_hash(design_sha256), "R35_G2_RAW_DESIGN_PIN")
    measured = entry.rows(anonymous["rows"], ROLES[design["role"]], "R35_G2_PREDICTION_ROSTER")
    need(set(measured) == set(captures) == {r["id"] for r in design["rows"]}, "R35_G2_EXACT_LABEL_JOIN")
    rows = []
    for source in design["rows"]:
        row = measured[source["id"]]
        receipts = captures[source["id"]]
        need(set(receipts) == set(ipa.PROVIDERS) and all(entry.is_hash(v) for v in receipts.values()),
             "R35_G2_FOUR_ORIGINAL_CAPTURES")
        rows.append(dict(id=source["id"], pcm_sha256=row["pcm_sha256"], condition_id=source["condition_id"],
                         acoustic_id=prediction(row["result"]), open_condition_id=None, receipt_sha256=receipts))
    return dict(schema="kws-final-ipa-evidence-v1", role=design["role"], batch_id=design["batch_id"],
                **identity, design_sha256=design_sha256, rows=rows, rows_sha256=ipa.digest(rows))


def add_arguments(parser):
    for name in ("entry", "source-registration", "repo", "stage", "native-journal"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("source-registration-sha256", "source-registration-ref"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--prior-gate", type=Path, action="append", default=[])


def context_argv(a):
    args = []
    for name in ("entry", "source_registration", "source_registration_sha256", "source_registration_ref",
                 "repo", "stage", "native_journal"):
        args += ["--" + name.replace("_", "-"), str(getattr(a, name))]
    for path in a.prior_gate:
        args += ["--prior-gate", str(path)]
    return args


def scores(directory, stage, rows, p, registration_sha, protocol_sha):
    # This is saved-byte replay only; historical G1 verification is unchanged.
    ids = [row["id"] for row in rows]
    size = len(rows)
    manifest_sha = sha(stage / "controls/blind/manifest.json")
    evidence = {}
    counts = {}
    for kind, channels in (("english", 768), ("native", 1024), ("score", None)):
        folder = directory / kind
        need(not (folder / "failed.json").exists(), "NO_R35_STAGE_FAILURE")
        done = read(folder / "completed.json")
        reg = read(folder / "registration.json")
        need(done["stage"] == kind and done["attempted"] == done["returned"] == done["completed"] == size
             and done["manifest_sha256"] == manifest_sha and done["training_authority"] is False,
             "COMPLETE_R35_STAGE")
        need(reg.get("schema") == "kws-r35-g2-anonymous-stage-v1"
             and reg["stage"] == kind and reg["role"] == stage.name and reg["freeze_sha256"] == FREEZE
             and reg["frozen_readout_sha256"] == READOUT and reg["cutoffs"] == list(CUTS.values())
             and reg["runner_sha256"] == sha(HERE / "r35_g2_run.py")
             and reg["protocol_sha256"] == protocol_sha
             and reg["manifest_sha256"] == manifest_sha and reg["source_registration_sha256"] == registration_sha
             and reg["source_labels_opened"] is False, "FIXED_ANONYMOUS_R35_IDENTITY")
        counts[kind] = {key: done[key] for key in ("attempted", "returned", "completed")}
        for suffix in ((".started.json", ".returned.json") if kind == "score"
                       else (".started.json", ".forward-returned.json", ".returned.json")):
            roster(folder, suffix, ids)
        if kind == "score":
            need(sha(folder / "anonymous-predictions.json") == done["prediction_sha256"]
                 and done["source_labels_opened"] is False, "FROZEN_PREDICTION_SEAL")
            evidence[kind] = done["prediction_sha256"]
            continue
        expected_runtime = runtime_spec(p, kind)
        loaded_sha = runtime_receipt(folder, kind, p, registration_sha, protocol_sha)
        evidence[kind + "_runtime"] = loaded_sha
        need(sha(folder / "features.npz") == done["archive_sha256"], "ENCODER_ARCHIVE_SEAL")
        with zipfile.ZipFile(folder / "features.npz") as archive:
            need(sorted(archive.namelist()) == ["features.npy", "ids.npy"], "NUMERIC_ARCHIVE_MEMBERS")
            meta, raw_ids = npy(archive.read("ids.npy"))
            need(meta["descr"] == "<U32" and meta["shape"] == (size,)
                 and [raw_ids[i:i + 128].decode("utf-32-le").rstrip("\0") for i in range(0, len(raw_ids), 128)] == ids,
                 "ENCODER_ORDERED_IDS")
            meta, raw_features = npy(archive.read("features.npy"))
            width = 3 * 15 * channels * 4
            need(meta["descr"] == "<f4" and meta["shape"] == (size, 3, 15, channels)
                 and len(raw_features) == size * width, "ENCODER_GEOMETRY")
            floats(raw_features)
        for index, row in enumerate(rows):
            ident = row["id"]
            began = read(folder / (ident + ".started.json"))
            first = read(folder / (ident + ".forward-returned.json"))
            returned = read(folder / (ident + ".returned.json"))
            need(began["attempt"] == 1 and began["pcm_sha256"] == first["pcm_sha256"] == returned["pcm_sha256"] == row["pcm_sha256"]
                 and sha(folder / (ident + ".npy")) == first["feature_sha256"] == returned["feature_sha256"],
                 "ENCODER_FIRST_RETURN")
            need(began.get("model_loaded_sha256") == first.get("model_loaded_sha256") == loaded_sha,
                 "ENCODER_ROW_RUNTIME_JOIN")
            check_runtime(began.get("observed_runtime"), expected_runtime)
            check_runtime(first.get("observed_runtime"), expected_runtime)
            meta, raw = npy(regular(folder / (ident + ".npy")).read_bytes())
            need(meta["descr"] == "<f4" and meta["shape"] == (3, 15, channels)
                 and raw == raw_features[index * width:(index + 1) * width], "NPY_TO_NPZ_EXACT_JOIN")
            if kind == "native":
                need(sha(folder / (ident + ".f32")) == first["logits_sha256"], "NATIVE_LOGIT_FIRST_RETURN")
                original_raw = regular(stage / "observations/phoneme" / (ident + ".f32")).read_bytes()
                replay_raw = regular(folder / (ident + ".f32")).read_bytes()
                original, replay = floats(original_raw), floats(replay_raw)
                need(len(original) == len(replay), "NATIVE_REPLAY_SHAPE")
                errors = [abs(a - b) for a, b in zip(original, replay, strict=True)]
                left, right = argmax(original), argmax(replay)
                comparison = {"id": ident, "exact": original_raw == replay_raw,
                              "maximum_absolute_error": max(errors), "mean_absolute_error": sum(errors) / len(errors),
                              "argmax_agreement": sum(a == b for a, b in zip(left, right, strict=True)) / len(left)}
                recorded = read(folder / (ident + ".comparison.json"))
                need(recorded in done["native_observer_comparisons"] and recorded["id"] == ident
                     and recorded["exact"] == comparison["exact"] and all(math.isclose(recorded[k], comparison[k], rel_tol=1e-12, abs_tol=1e-12)
                     for k in ("maximum_absolute_error", "mean_absolute_error", "argmax_agreement")), "REPLAY_MEASUREMENT_READBACK")
                need(comparison["maximum_absolute_error"] <= .001 and comparison["mean_absolute_error"] <= .0001
                     and comparison["argmax_agreement"] >= .999, "ORIGINAL_NATIVE_REPLAY_TOLERANCE")
        evidence[kind] = done["archive_sha256"]
    predictions = table(read(directory / "score/anonymous-predictions.json")["rows"])
    need(set(predictions) == set(ids), "COMPLETE_FROZEN_PREDICTIONS")
    for row in rows:
        ident = row["id"]; value = predictions[ident]["result"]
        start = read(directory / "score" / (ident + ".started.json"))
        need(predictions[ident]["pcm_sha256"] == start["pcm_sha256"] == row["pcm_sha256"] and start["attempt"] == 1
             and value == read(directory / "score" / (ident + ".returned.json"))
             and set(value) == {"prediction", "raw", "margin"} and value["raw"] in (*NAMES, "OTHER")
             and type(value["margin"]) in (int, float) and math.isfinite(value["margin"]), "ORIGINAL_R35_READOUT")
        expected = fixed_prediction(value["raw"], value["margin"])
        need(value["prediction"] == expected, "UNCHANGED_STRICT_TARGET_CUTS")
    return predictions, evidence, counts



def evaluate(a):
    """Use all original observer returns, then one bounded pass per encoder/readout."""
    import english_kws_v7_r13_bridge as bridge
    registration, g1 = bridge.source_registration(a)
    contract = bridge.source_contract()
    design = read(a.design)
    contract.validate(design)
    a.role = design["role"]
    need(a.role in ROLES and sha(a.design) == registration["preregistered"][a.role]["design_sha256"]
         and design["batch_id"] == registration["preregistered"][a.role]["batch_id"], "R35_G2_REGISTERED_DESIGN")
    a.manifest = a.stage / "controls/blind/manifest.json"
    a.manifest_sha256 = sha(a.manifest)
    _, _, protocol, rows = execution_context(a)
    need({r["id"] for r in design["rows"]} == {r["id"] for r in rows}, "R35_G2_DESIGN_UNIVERSE")
    journal_path = a.probe / "voxcpm_native_journal.py"
    need(sha(journal_path) == bridge.JOURNAL_SHA and sha(a.probe / "verify.py") == bridge.PROBE_SHA,
         "R35_G2_NATIVE_VERIFIER")
    journal = bridge.module(journal_path, "r35_g2_native_acquisition")
    journal.PROBE = a.probe
    native_binding = journal.verify_batch(a.native_journal, design,
        {r["id"]: r["pcm_sha256"] for r in rows}, registration)
    bridge.previous_gates(a, registration, g1, a.role,
        (read(a.native_journal / "PLAN.json"), read(a.native_journal / "SEALED.json")))
    # The helper's observer expectation is explicitly the NEW G2 launcher;
    # all original provider/worker/asset/first-return contracts remain fixed.
    observer_contract = dict(protocol, observer_implementation_sha256=registration["observer_launcher_sha256"])
    observed, observer_seals = frozen_verify.observers(a.stage, rows, observer_contract,
                                                       a.source_registration_sha256)
    need(not os.path.lexists(a.output), "R35_G2_NEW_EVALUATION")
    a.output.mkdir(mode=0o700)
    write(a.output / "STARTED.json", dict(role=a.role, source_registration_sha256=a.source_registration_sha256,
          manifest_sha256=a.manifest_sha256, automatic_retry=False, training_authority=False))
    composite = a.stage / "r35"
    composite.mkdir(mode=0o700, exist_ok=False)
    try:
        env = dict(os.environ, **formal.BLAS_ENVIRONMENT, PYTHONDONTWRITEBYTECODE="1")
        for kind in ("english", "native", "score"):
            command = [str(a.encoder_python), "-I", "-B", str(HERE / "r35_g2_run.py"), kind,
                       *context_argv(a), "--role", a.role, "--candidate", str(a.candidate),
                       "--manifest", str(a.manifest), "--manifest-sha256", a.manifest_sha256,
                       "--output", str(composite / kind), "--weights", str(a.weights),
                       "--english-weights", str(a.english_weights),
                       "--phoneme-observer", str(a.stage / "observations/phoneme")]
            if kind == "score":
                command += ["--english-features", str(composite / "english"),
                            "--native-features", str(composite / "native")]
            write(a.output / (kind + ".invocation.json"), dict(command=command, attempt=1,
                  maximum_rows=len(rows), automatic_retry=False))
            with (a.output / (kind + ".stdout.log")).open("xb") as out, (a.output / (kind + ".stderr.log")).open("xb") as err:
                formal.bounded_process(command, stdout=out, stderr=err, timeout=1800, env=env)
        predictions, scoring_evidence, scoring_counts = scores(composite, a.stage, rows, protocol,
            a.source_registration_sha256, g1["scoring_protocol_sha256"])
        anonymous_path = composite / "score/anonymous-predictions.json"
        anonymous = read(anonymous_path)
        need({r["id"]: r for r in anonymous["rows"]} == predictions, "R35_G2_SAVED_SCORE_READBACK")
        shutil.copyfile(anonymous_path, a.output / "ANONYMOUS.json")
        shutil.copyfile(a.manifest, a.output / "MANIFEST.json")
        captures = {r["id"]: {provider: sha(a.stage / "observations" / provider / (r["id"] + ".capture.json"))
                    for provider in ipa.PROVIDERS} for r in rows}
        completion = dict(schema="kws-r35-g2-scoring-completed-v1", role=a.role, rows=len(rows), attempts=1,
            manifest_sha256=a.manifest_sha256, anonymous_sha256=sha(anonymous_path),
            source_registration_sha256=a.source_registration_sha256,
            runner_sha256=sha(HERE / "r35_g2_run.py"), observer_launcher_sha256=registration["observer_launcher_sha256"],
            model_manifest_sha256=g1["scorer_sha256"], thresholds_sha256=g1["thresholds_sha256"],
            observer_counts={provider: dict(attempted=c["attempted"], returned=c["returned"], completed=len(rows))
                             for provider, c in observed.items()},
            observer_seals=observer_seals, scoring_counts=scoring_counts, scoring_evidence=scoring_evidence,
            capture_receipts_sha256=ipa.digest(captures),
            training_authority=False)
        write(a.output / "SCORING_COMPLETED.json", completion)
        evidence = project(design, anonymous, captures, ipa.scoring_identity(g1), sha(a.design))
        evidence["native_acquisition"] = native_binding
        evidence["r35_binding"] = dict(schema="kws-r35-final-ipa-score-binding-v1",
            source_protocol_sha256=ipa.REGISTRY_SHA256, g1_admission_sha256=g1["g1_files"]["ADMISSION.json"],
            anonymous_sha256=sha(anonymous_path), source_manifest_sha256=a.manifest_sha256,
            source_registration_sha256=a.source_registration_sha256, design_sha256=sha(a.design),
            worker_sha256=ipa.R13_WORKER_SHA256, completion_sha256=sha(a.output / "SCORING_COMPLETED.json"),
            runner_sha256=sha(HERE / "r35_g2_run.py"), observer_launcher_sha256=registration["observer_launcher_sha256"])
        native = a.output / "native" / a.role
        native.mkdir(parents=True)
        for name in ("PLAN.json", "SEALED.json"):
            shutil.copyfile(a.native_journal / name, native / name)
        if a.role == "formal96":
            lineage = journal.formal_sources(native, native_binding)
            for row in evidence["rows"]:
                row["native_source"] = lineage[row["id"]]
            evidence["rows_sha256"] = ipa.digest(evidence["rows"])
        verify_anonymous({name: (a.output / name).read_bytes() for name in SCORING_FILES}, evidence, g1)
        write(a.output / "FINAL_IPA_EVIDENCE.json", evidence)
        for name, source in (("DESIGN.json", a.design), ("SOURCE_REGISTRATION.json", a.source_registration)):
            shutil.copyfile(source, a.output / name)
        if a.role == "formal96":
            return 0
        gate = contract.gates(design, evidence, sha(a.design))
        gate.update(native_acquisition=native_binding, r35_binding=evidence["r35_binding"])
        write(a.output / "GATE.json", gate)
        return 0 if gate["passed"] else 2
    except BaseException as exc:
        write(a.output / "FAILED.json", dict(error_type=type(exc).__name__, error=str(exc),
              automatic_retry=False, training_authority=False))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    for name in ("design", "candidate", "probe", "weights", "english-weights", "encoder-python", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    return evaluate(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
