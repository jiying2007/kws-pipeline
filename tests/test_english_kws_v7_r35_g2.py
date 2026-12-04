"""Constructed R35→G2→silver custody tests; no generated speech or model calls.

Only this test process registers the synthetic G1 model/protocol fixture. The
production registry still accepts only the exact reviewed R35/R37 hashes.
"""
import copy
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
sys.path.insert(0, str(ROOT / "tests"))
import r35_entry as entry
import r35_g2 as g2
import r35_g2_observe as observer
import english_kws_v7_final_ipa as ipa
import english_kws_v7_r13_bridge as bridge
import english_kws_v7_voxcpm_prepare as prepare
import test_english_kws_v7_r35_entry as entry_fixture
import test_english_kws_dual_track_v7_silver as silver_fixture

encoded = entry_fixture.encoded
h = entry_fixture.h


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value))


def design_fixture(role):
    result = dict(schema="kws-final-ipa-design-v1", role=role, batch_id="fixture-" + role,
                  protocol_sha256=ipa.REGISTRY_SHA256, open_phones=prepare.OPEN, rows=[])
    for person in range(2):
        if role == "voxcpm_targets":
            cells = [(name, arm, "normal") for name in sorted(ipa.TARGETS) for arm in ("explicit", "spelling")]
        elif role == "voxcpm_nears":
            cells = [(name, arm, "normal") for name in sorted(ipa.NAMED - ipa.TARGETS)
                     for arm in ("explicit", "spelling") if (name, arm) != ("BOSEN_Z", "spelling")]
        else:
            cells = [(name, "explicit", speed) for name in sorted(ipa.NAMED)
                     for speed in (("slow", "normal", "fast") if name in ipa.TARGETS else ("normal",))]
            cells += [(name, "spelling", "normal") for name in prepare.OPEN]
        for name, arm, speed in cells:
            ident = h([role, person, name, arm, speed])[:32]
            seed_name = "BOSEN_S" if name == "BOSEN_Z" else name
            result["rows"].append(dict(id=ident, parent_id=ident, voice_family="fixture-voice-" + str(person),
                engine="fixture-VoxCPM", condition_id=name, arm=arm, speed=speed,
                seed=int(h([person, seed_name])[:8], 16)))
    bridge.source_contract().validate(result)
    return result


def observed_fixture(design, g1, rows=None):
    """Construct metadata, not a genuine completion or acoustic qualification."""
    if rows is None:
        rows = [dict(id=r["id"], pcm_sha256=h("pcm" + r["id"]), samples=7200,
                     wav_sha256=h("wav" + r["id"])) for r in design["rows"]]
    manifest = {"rows": rows}  # Exact frozen native journal envelope.
    anonymous = dict(schema="kws-r35-g2-anonymous-v1", manifest_sha256=entry.digest(encoded(manifest)),
        model_manifest_sha256=g1["scorer_sha256"], thresholds_sha256=g1["thresholds_sha256"],
        source_labels_opened=False, training_authority=False, rows=[])
    for source, intended in zip(rows, design["rows"], strict=True):
        actual = intended["condition_id"] if intended["condition_id"] in ipa.NAMED else "OTHER"
        anonymous["rows"].append(dict(id=source["id"], pcm_sha256=source["pcm_sha256"],
                                     result=dict(raw=actual, margin=1.0, prediction=actual)))
    captures = {r["id"]: {p: h(p + r["id"]) for p in ipa.PROVIDERS} for r in rows}
    evidence = g2.project(design, anonymous, captures, ipa.scoring_identity(g1), entry.digest(encoded(design)))
    size = len(rows)
    done = dict(schema="kws-r35-g2-scoring-completed-v1", role=design["role"], rows=size, attempts=1,
        source_registration_sha256=h("fixture-source"),
        runner_sha256=g2.sha(g2.HERE / "r35_g2_run.py"),
        observer_launcher_sha256=g2.sha(g2.HERE / "r35_g2_observe.py"),
        model_manifest_sha256=g1["scorer_sha256"], thresholds_sha256=g1["thresholds_sha256"],
        observer_counts={p: dict(attempted=size, returned=size, completed=size) for p in ipa.PROVIDERS},
        observer_seals={p: dict(sealed_sha256=h(p), completion_sha256=h(p + "done")) for p in ipa.PROVIDERS},
        scoring_counts={p: dict(attempted=size, returned=size, completed=size) for p in ("english", "native", "score")},
        scoring_evidence={p: h(p) for p in ("english", "native", "score", "english_runtime", "native_runtime")},
        training_authority=False)
    evidence["r35_binding"] = dict(schema="kws-r35-final-ipa-score-binding-v1", source_protocol_sha256=ipa.REGISTRY_SHA256,
        g1_admission_sha256=g1["g1_files"]["ADMISSION.json"], source_registration_sha256=done["source_registration_sha256"],
        design_sha256=entry.digest(encoded(design)), worker_sha256=ipa.R13_WORKER_SHA256,
        runner_sha256=done["runner_sha256"], observer_launcher_sha256=done["observer_launcher_sha256"])
    return evidence, anonymous, manifest, done


def reseal(evidence, anonymous, manifest, done):
    """Attack tests rehash all outer metadata so semantic checks must reject."""
    binding = evidence["r35_binding"]
    binding["source_manifest_sha256"] = anonymous["manifest_sha256"] = entry.digest(encoded(manifest))
    binding["anonymous_sha256"] = entry.digest(encoded(anonymous))
    done.update(manifest_sha256=binding["source_manifest_sha256"], anonymous_sha256=binding["anonymous_sha256"],
                capture_receipts_sha256=ipa.digest({r["id"]: r.get("receipt_sha256") for r in evidence["rows"]}))
    done["scoring_evidence"]["score"] = binding["anonymous_sha256"]
    binding["completion_sha256"] = entry.digest(encoded(done))
    evidence["rows_sha256"] = ipa.digest(evidence["rows"])
    return dict(zip(g2.SCORING_FILES, map(encoded, (anonymous, manifest, done))))


def npy_bytes(descr, shape, raw):
    header = repr(dict(descr=descr, fortran_order=False, shape=shape)).encode()
    header += b" " * ((-len(header) - 11) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + raw


def saved_encoder_fixture(root, g1):
    """Real NPY/NPZ and original first-return files containing only zero vectors."""
    stage = root / "voxcpm_targets"
    rows = [dict(id=f"{i:032x}", pcm_sha256=h(["saved-vector", i])) for i in range(8)]
    manifest = stage / "controls/blind/manifest.json"; dump(manifest, {"rows": rows})
    protocol = {"encoder_runtime": copy.deepcopy(g2.formal.ENCODER_RUNTIME)}
    registration_sha = h("vector-source-registration")
    protocol_sha = g1["scoring_protocol_sha256"]
    for kind, channels in (("english", 768), ("native", 1024), ("score", None)):
        folder = stage / "r35" / kind; folder.mkdir(parents=True)
        reg = dict(schema="kws-r35-g2-anonymous-stage-v1", stage=kind, role=stage.name,
            freeze_sha256=g2.FREEZE, frozen_readout_sha256=g2.READOUT, cutoffs=list(g2.CUTS.values()),
            runner_sha256=g2.sha(g2.HERE / "r35_g2_run.py"), protocol_sha256=protocol_sha,
            manifest_sha256=entry.sha(manifest), source_registration_sha256=registration_sha,
            source_labels_opened=False, encoder_runtime=protocol["encoder_runtime"].get(kind))
        dump(folder / "registration.json", reg)
        done = dict(stage=kind, attempted=8, returned=8, completed=8,
                    manifest_sha256=entry.sha(manifest), training_authority=False)
        if kind == "score":
            predictions = []
            for row in rows:
                result = dict(raw="OTHER", margin=100., prediction="OTHER")
                dump(folder / (row["id"] + ".started.json"), dict(attempt=1, pcm_sha256=row["pcm_sha256"]))
                dump(folder / (row["id"] + ".returned.json"), result)
                predictions.append(dict(row, result=result))
            dump(folder / "anonymous-predictions.json", {"rows": predictions})
            done.update(prediction_sha256=entry.sha(folder / "anonymous-predictions.json"), source_labels_opened=False)
        else:
            runtime = protocol["encoder_runtime"][kind]
            loaded = dict(schema="kws-r35-g2-encoder-runtime-v1", stage=kind, protocol_sha256=protocol_sha,
                source_registration_sha256=registration_sha, runner_sha256=reg["runner_sha256"],
                neural_audio_entries=0, runtime_observed_after_model_load=True, requested_runtime=runtime,
                observed_runtime=runtime)
            dump(folder / "model-loaded.json", loaded)
            loaded_sha = entry.sha(folder / "model-loaded.json")
            feature = bytes(3 * 15 * channels * 4)
            with zipfile.ZipFile(folder / "features.npz", "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("ids.npy", npy_bytes("<U32", (8,), "".join(r["id"] for r in rows).encode("utf-32-le")))
                archive.writestr("features.npy", npy_bytes("<f4", (8, 3, 15, channels), feature * 8))
            comparisons = []
            for row in rows:
                ident = row["id"]
                path = folder / (ident + ".npy"); path.write_bytes(npy_bytes("<f4", (3, 15, channels), feature))
                dump(folder / (ident + ".started.json"), dict(attempt=1, pcm_sha256=row["pcm_sha256"],
                      model_loaded_sha256=loaded_sha, observed_runtime=runtime))
                first = dict(pcm_sha256=row["pcm_sha256"], feature_sha256=entry.sha(path),
                             model_loaded_sha256=loaded_sha, observed_runtime=runtime)
                if kind == "native":
                    raw = bytes(392 * 4)
                    logits = folder / (ident + ".f32"); logits.write_bytes(raw)
                    original = stage / "observations/phoneme" / (ident + ".f32")
                    original.parent.mkdir(exist_ok=True, parents=True); original.write_bytes(raw)
                    first["logits_sha256"] = entry.sha(logits)
                    comparison = dict(id=ident, exact=True, maximum_absolute_error=0., mean_absolute_error=0., argmax_agreement=1.)
                    dump(folder / (ident + ".comparison.json"), comparison); comparisons.append(comparison)
                dump(folder / (ident + ".forward-returned.json"), first)
                dump(folder / (ident + ".returned.json"), dict(pcm_sha256=row["pcm_sha256"], feature_sha256=entry.sha(path)))
            done.update(archive_sha256=entry.sha(folder / "features.npz"), observed_runtime=runtime,
                        model_loaded_sha256=loaded_sha, native_observer_comparisons=comparisons)
        dump(folder / "completed.json", done)
    return stage, rows, protocol, registration_sha, protocol_sha


class G2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        silver_fixture.V7AdmissionTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        silver_fixture.V7AdmissionTests.tearDownClass()

    def setUp(self):
        self.fixture = entry_fixture.EntryTests("test_exact_intake_is_read_without_fabricating_future_gates")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.g1 = entry.entry(self.fixture.entry)
        model = patch.object(entry, "R35_MODEL", self.g1["scorer_sha256"])
        model.start(); self.addCleanup(model.stop)

    def artifacts(self, role="voxcpm_confirmation"):
        design = design_fixture(role)
        artifacts = observed_fixture(design, self.g1)
        return design, artifacts

    def test_complete_8_22_32_gates_keep_original_counts_and_unknown_open_rows(self):
        for role, size in (("voxcpm_targets", 8), ("voxcpm_nears", 22), ("voxcpm_confirmation", 32)):
            with self.subTest(role=role):
                design, parts = self.artifacts(role)
                evidence, anonymous, _, _ = parts
                g2.verify_anonymous(reseal(*parts), evidence, self.g1)
                gate = bridge.source_contract().gates(design, evidence, entry.digest(encoded(design)))
                self.assertTrue(gate["passed"])
                self.assertEqual((gate["planned_rows"], gate["receipt_count"]), (size, size * 4))
                ipa.verify_gate_counts(gate)
                if role == "voxcpm_confirmation":
                    self.assertEqual(sum(r["acoustic_id"] == "UNKNOWN" for r in evidence["rows"]), 8)
                    self.assertEqual(gate["counts"]["own_supported"]["MERO"], 6)
                    self.assertEqual(gate["counts"]["own_supported"]["MIRO"], 2)
                    anonymous["rows"].pop()  # Cannot drop an unknown from the 32 denominator.
                    with self.assertRaisesRegex(ValueError, "R35_G2_PREDICTION_ROWS"):
                        g2.verify_anonymous(reseal(*parts), evidence, self.g1)

    def test_global_other_and_exact_target_cut_never_become_training_negatives(self):
        for raw, margin in (("OTHER", 100.), ("MERO", .15), ("VOSEN", .15)):
            value = dict(raw=raw, margin=margin, prediction="OTHER")
            self.assertEqual(g2.prediction(value), "UNKNOWN")
            for cell in ("mero-normal", "vosen-normal", "bosen-s", "hello", "morning"):
                for candidate in ipa.TARGETS:
                    result = ipa.decision(cell, candidate, dict(acoustic_id=g2.prediction(value), open_condition_id=None))
                    self.assertEqual(result[:2], ("unknown", None))
        for name in ipa.TARGETS:
            self.assertEqual(g2.prediction(dict(raw=name, margin=.15000001, prediction=name)), name)
        with self.assertRaisesRegex(ValueError, "R35_G2_STRICT_FIXED_CUT"):
            g2.prediction(dict(raw="MERO", margin=.15, prediction="MERO"))

    def test_target_near_and_confirmation_thresholds_unchanged(self):
        for role in ("voxcpm_targets", "voxcpm_nears", "voxcpm_confirmation"):
            design, parts = self.artifacts(role)
            evidence = parts[0]
            index = next(i for i, r in enumerate(design["rows"]) if r["arm"] == "explicit")
            evidence["rows"][index]["acoustic_id"] = "UNKNOWN"
            self.assertFalse(bridge.source_contract().gates(design, evidence, h("design"))["passed"])
            evidence["rows"][index]["acoustic_id"] = "VOSEN" if design["rows"][index]["condition_id"] != "VOSEN" else "MERO"
            self.assertFalse(bridge.source_contract().gates(design, evidence, h("design"))["passed"])

    def test_missing_observer_encoder_or_first_return_count_rejected_after_rehash(self):
        for section, roster in (("observer_counts", ipa.PROVIDERS), ("scoring_counts", ("english", "native", "score")),
                               ("observer_seals", ipa.PROVIDERS), ("scoring_evidence", ("english", "native"))):
            for item in roster:
                with self.subTest(section=section, item=item):
                    _, parts = self.artifacts()
                    del parts[3][section][item]
                    with self.assertRaises(ValueError):
                        g2.verify_anonymous(reseal(*parts), parts[0], self.g1)
        for key in ("attempted", "returned", "completed"):
            _, parts = self.artifacts()
            parts[3]["scoring_counts"]["native"][key] = 31
            with self.assertRaisesRegex(ValueError, "COMPLETE_COMPONENT_COUNTS"):
                g2.verify_anonymous(reseal(*parts), parts[0], self.g1)

    def test_duplicate_row_missing_capture_and_invented_open_identity_rejected(self):
        for member in (0, 1, 2):
            _, parts = self.artifacts()
            parts[member]["rows"][-1] = copy.deepcopy(parts[member]["rows"][0])
            with self.assertRaises(ValueError):
                g2.verify_anonymous(reseal(*parts), parts[0], self.g1)
        for mutate in (lambda r: r["receipt_sha256"].pop("whisper"),
                       lambda r: r.update(acoustic_id="OTHER", open_condition_id="HELLO_THERE")):
            _, parts = self.artifacts()
            mutate(parts[0]["rows"][-1])
            with self.assertRaises(ValueError):
                g2.verify_anonymous(reseal(*parts), parts[0], self.g1)

    def test_old_mixed_models_protocols_and_scoring_bytes_rejected(self):
        for scorer in (ipa.R13_SCORER_SHA256, ipa.R17_SCORER_SHA256, h("unregistered-model")):
            registration = dict(self.g1, scorer_sha256=scorer)
            with self.assertRaises(ValueError):
                ipa.scoring_generation(registration)
        with self.assertRaisesRegex(ValueError, "REGISTERED_R35"):
            ipa.scoring_generation(dict(self.g1, scoring_protocol_sha256=ipa.R17_SCORING_PROTOCOL_SHA256))
        _, parts = self.artifacts()
        parts[1]["model_manifest_sha256"] = ipa.R17_SCORER_SHA256
        with self.assertRaisesRegex(ValueError, "ANONYMOUS_IDENTITY"):
            g2.verify_anonymous(reseal(*parts), parts[0], self.g1)
        _, parts = self.artifacts()
        blobs = reseal(*parts); blobs["ANONYMOUS.json"] += b" "
        with self.assertRaisesRegex(ValueError, "SCORING_BYTES"):
            g2.verify_anonymous(blobs, parts[0], self.g1)

    def test_public_source_registration_binds_actual_g1_and_current_executables(self):
        repo, git = self.fixture.publish()
        g1 = entry.entry(self.fixture.entry)
        source = dict(g1, schema="kws-r35-final-ipa-source-registration-v1", worker_sha256=ipa.R13_WORKER_SHA256,
            g1_entry_sha256=entry.sha(self.fixture.entry / "ENTRY.json"), training_authority=False,
            source_calls_at_preparation=0, g2_code_pins=g2.code_pins(),
            observer_launcher_sha256=g2.sha(g2.HERE / "r35_g2_observe.py"),
            scoring_runner_sha256=g2.sha(g2.HERE / "r35_g2_run.py"))
        path = repo / "source.json"; dump(path, source)
        git("add", "source.json"); git("commit", "-m", "synthetic G2 source registration")
        revision = git("rev-parse", "HEAD"); git("update-ref", "refs/remotes/origin/main", revision)
        a = SimpleNamespace(entry=self.fixture.entry, repo=repo, source_registration=path,
            source_registration_sha256=entry.sha(path), source_registration_ref=revision + ":source.json")
        self.assertEqual(bridge.source_registration(a), (source, g1))
        for key in ("observer_launcher_sha256", "scoring_runner_sha256"):
            changed = copy.deepcopy(source); changed[key] = h("old-launcher")
            with self.assertRaisesRegex(ValueError, "REGISTERED_EXECUTABLES"):
                g2.validate_registration(changed)
        source["g2_code_pins"][g2.CODE_FILES[0]] = h("changed-implementation")
        with self.assertRaisesRegex(ValueError, "REGISTERED_EXECUTABLES"):
            g2.validate_registration(source)

    def test_failed_calibration_rejected_before_source_scoring(self):
        self.fixture.docs["CALIBRATION.json"]["passed"] = False
        self.fixture.refresh()
        blobs = {name: (self.fixture.entry / name).read_bytes() for name in entry.FILES}
        registration = dict(self.g1, g1_files={name: entry.digest(raw) for name, raw in blobs.items()},
                            thresholds_sha256=entry.sha(self.fixture.entry / "THRESHOLDS.json"))
        with self.assertRaisesRegex(ValueError, "ORIGINAL_PASS_REQUIRED"):
            g2.verify_g1_files(blobs, {"scorer_blind": self.fixture.docs["GATE.json"]}, registration)

    def test_attempt_key_survives_output_and_registration_changes(self):
        a = SimpleNamespace(entry=self.fixture.entry, role="voxcpm_targets", output=self.root / "first",
                            source_registration_sha256=h("source-1"), manifest_sha256=h("manifest"))
        source = dict(g1_entry_sha256=h("entry"), preregistered={a.role:
                      dict(design_sha256=h("design"), native_plan_sha256=h("native-plan"))})
        g2.claim_attempt(a, "native", source)
        a.output = self.root / "different"; a.source_registration_sha256 = h("source-2")
        with self.assertRaises(FileExistsError):
            g2.claim_attempt(a, "native", source)

    def test_frozen_journal_rows_only_manifest_is_consumed_without_rewriting(self):
        blind = self.root / "voxcpm_targets/controls/blind"; blind.mkdir(parents=True)
        rows = []
        for index in range(8):
            ident = f"{index:032x}"; pcm = struct.pack("<h", index + 1) * 6400
            wav = blind / (ident + ".wav")
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 2, 16000, 6400, "NONE", "not compressed")); stream.writeframes(pcm)
            rows.append(dict(id=ident, samples=6400, pcm_sha256=entry.digest(pcm), wav_sha256=entry.sha(wav)))
        path = blind / "manifest.json"; dump(path, {"rows": rows}); original = path.read_bytes()
        self.assertEqual(g2.anonymous_manifest(path, entry.sha(path), 8), rows)
        with patch.object(observer, "ROWS", 8):
            self.assertEqual(observer.validate_manifest(path, entry.sha(path)), rows)
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(ValueError):
            g2.formal.manifest(path, entry.sha(path), 8)  # Different immutable G1 contract.
        dump(path, dict(rows=rows, condition_id="MERO"))
        with self.assertRaisesRegex(ValueError, "NATIVE_MANIFEST_SCHEMA"):
            g2.anonymous_manifest(path, entry.sha(path), 8)

    def test_saved_numeric_encoder_and_readout_returns_replay_with_original_tolerance(self):
        stage, rows, protocol, registration_sha, protocol_sha = saved_encoder_fixture(self.root, self.g1)
        def verify():
            return g2.scores(stage / "r35", stage, rows, protocol, registration_sha, protocol_sha)
        predictions, evidence, counts = verify()
        self.assertEqual(len(predictions), 8)
        self.assertEqual(set(evidence), {"english", "native", "score", "english_runtime", "native_runtime"})
        self.assertEqual(set(counts), {"english", "native", "score"})
        for kind in ("english", "native", "score"):
            folder = stage / "r35" / kind; hidden = folder.with_name(kind + "-missing")
            folder.rename(hidden)
            try:
                with self.assertRaisesRegex(ValueError, "R35_REGULAR_FILE"):
                    verify()
            finally:
                hidden.rename(folder)
        first = stage / "r35/native" / (rows[0]["id"] + ".forward-returned.json")
        original = first.read_bytes(); first.unlink()
        with self.assertRaisesRegex(ValueError, "COMPLETE_ORIGINAL_FILE_ROSTER"):
            verify()
        first.write_bytes(original)
        extra = stage / "r35/english" / ("f" * 32 + ".returned.json")
        extra.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "COMPLETE_ORIGINAL_FILE_ROSTER"):
            verify()
        extra.unlink()
        path = stage / "r35/native/registration.json"; registration = entry.read(path)
        registration["runner_sha256"] = h("old-R37-runner"); dump(path, registration)
        with self.assertRaisesRegex(ValueError, "FIXED_ANONYMOUS_R35_IDENTITY"):
            verify()

    def test_observer_keeps_empty_and_rejected_first_returns_before_materialization(self):
        folder = self.root / "native-first-return"; folder.mkdir()
        def rejected(value):
            self.assertEqual(value, "")
            self.assertTrue((folder / ("0" * 32 + ".native-return.json")).is_file())
            raise ValueError("fixture materializer rejected its original return")
        with self.assertRaisesRegex(ValueError, "fixture materializer"):
            observer.materialize_after_preservation(folder, "0" * 32, "whisper", "", rejected, None)
        saved = entry.read(folder / ("0" * 32 + ".native-return.json"))
        self.assertEqual(saved["value"], {"type": "builtins.str", "value": ""})
        self.assertTrue(saved["capture_before_materialization"])
        self.assertFalse(saved["quality_validation_applied"])
        with self.assertRaises(FileExistsError):
            observer.materialize_after_preservation(folder, "0" * 32, "whisper", "retry", lambda x: x, None)

    def test_complete_g1_g2_formal96_packet_admission_and_both_snapshots(self):
        case = silver_fixture.V7AdmissionTests("test_exact_candidate_relative_manifests_and_split")
        case.setUp()
        case.root = self.root / "packet"; shutil.copytree(silver_fixture.V7AdmissionTests.root, case.root)
        design = dict(schema="kws-final-ipa-design-v1", role="formal96", batch_id=case.evidence["batch_id"],
            protocol_sha256=ipa.REGISTRY_SHA256, open_phones=bridge.source_contract().protocol["formal_open"],
            rows=[dict(r, engine="fixture-VoxCPM", voice_family=c["voice_family"])
                  for r, c in zip(case.evidence["rows"], case.corpus["rows"], strict=True)])
        bridge.source_contract().validate(design)
        manifest_rows = [dict(id=r["id"], pcm_sha256=r["pcm_sha256"], samples=c["pcm_samples"], wav_sha256=c["wav_sha256"])
                         for r, c in zip(design["rows"], case.corpus["rows"], strict=True)]
        evidence, anonymous, manifest, done = observed_fixture(design, self.g1, manifest_rows)
        for row, original in zip(evidence["rows"], case.evidence["rows"], strict=True):
            row.update(receipt_sha256=original["receipt_sha256"], native_source=original["native_source"])
        evidence["native_acquisition"] = case.evidence["native_acquisition"]
        case.evidence = evidence
        case.plan["source_plan_sha256"] = evidence["r35_binding"]["source_registration_sha256"]
        case.gates["scorer_blind"] = copy.deepcopy(self.fixture.docs["GATE.json"])
        for role in bridge.PRIOR["formal96"]:
            d, parts = self.artifacts(role); reseal(*parts)
            gate = bridge.source_contract().gates(d, parts[0], entry.digest(encoded(d)))
            gate["r35_binding"] = parts[0]["r35_binding"]
            gate["native_acquisition"] = dict(case.gates[role]["native_acquisition"], batch_id=d["batch_id"])
            case.gates[role] = gate
        blobs = reseal(evidence, anonymous, manifest, done)
        for name, raw in blobs.items():
            path = case.root / "scoring/r35" / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
        folder = case.root / "g1/r35"; folder.mkdir(parents=True)
        for name in entry.FILES:
            shutil.copyfile(self.fixture.entry / name, folder / name)
        case.plan["final_ipa"].update(self.g1, formal_evidence_sha256=ipa.digest(evidence),
                                      gates={role: ipa.digest(g) for role, g in case.gates.items()})
        for role, gate in case.gates.items():
            dump(case.root / "gates" / (role + ".json"), gate)
        result = silver_fixture.v7.build_admission(case.corpus, evidence, case.root, profile=silver_fixture.PROFILE,
                                                   plan=case.plan, gates=case.gates)
        self.assertTrue(result["summary"]["data_admitted"])
        self.assertFalse(result["summary"]["training_authorized"])
        for candidate, candidate_manifest in result["candidate_manifests"].items():
            self.assertTrue(candidate_manifest["training_snapshot_allowed"])
            self.assertEqual(candidate_manifest["balanced_groups_by_role"], {"train": 6, "development": 2})
            unknown = [r for r in candidate_manifest["rows"] if r["cell_id"] in ("hello", "morning")]
            self.assertEqual(len(unknown), 16)
            self.assertTrue(all(r["research_class"] is None and r["training_weight"] == 0 for r in unknown))
        # Exercise real packet inventory, admission CLI, separate snapshots and
        # source-only trainer readback; no optimizer or production plan mutation.
        case.packet_entry_and_reviewed_release(r13=True, expected_snapshot_rows=80)
        self.assertFalse(silver_fixture.v7trainer.load_plan()["enabled"])


if __name__ == "__main__":
    unittest.main()
