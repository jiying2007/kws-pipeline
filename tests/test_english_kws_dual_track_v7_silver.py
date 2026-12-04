"""Pure-byte fixtures for V7 candidate-relative admission; no model calls."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "automation"))
import english_kws_dual_track_v7_silver as v7
import english_kws_dual_track_v7_admit as v7cli
import english_kws_dual_track_v7_train as v7trainer
import english_kws_v7_final_ipa as ipa

PROFILE = json.loads((ROOT / "configs/research/english-pronunciation-profile-20261115.json").read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = v7.canonical(value)
    path.write_bytes(raw)
    return v7.sha(raw)


def r17_score_fixture(rows, manifest_sha, thresholds_sha):
    """Synthetic byte custody only; never a real scorer or G1 qualification."""
    raw = lambda value: json.dumps(value, sort_keys=True, indent=2).encode() + b"\n"
    original = dict(schema="kws-contrast-pronunciation-r13-anonymous-v1",
        model_manifest_sha256=ipa.R13_SCORER_SHA256, manifest_sha256=manifest_sha,
        threshold_source="development-R3", thresholds_sha256=ipa.R13_UPSTREAM_CUTS_SHA256,
        formal_gate_authority=False, training_authority=False, n=len(rows), rows=rows)
    upstream = raw(original)
    final = copy.deepcopy(original)
    final.update(schema="kws-contrast-pronunciation-r17-anonymous-v1",
        model_manifest_sha256=ipa.R17_SCORER_SHA256, threshold_source="external-frozen-R17",
        thresholds_sha256=thresholds_sha, upstream_model_sha256=ipa.R13_SCORER_SHA256,
        upstream_scores_sha256=v7.sha(upstream), upstream_scores_bytes=len(upstream),
        upstream_threshold_source=original["threshold_source"],
        upstream_thresholds_sha256=original["thresholds_sha256"])
    for row in final["rows"]:
        row["r17"] = dict(rejects=dict.fromkeys(("MERO","VOSEN","VOZEN"),False),
            upstream_r13_decision=row["research_decision"],
            upstream_r13_cut_outcomes=list(row["cut_outcomes"]))
    return raw(final), upstream


def score_row_fixture(row, decision, open_id=None):
    return dict(id=row["id"], pcm_sha256=row["pcm_sha256"],
        winner=decision if decision in ipa.NAMED else None, open_id=open_id,
        eligible=decision in ipa.NAMED, margin=1.0, decision=decision, research_decision=decision,
        cut_outcomes=["UNKNOWN",decision] if decision in ipa.NAMED else [decision,decision])


def gate_fixture(role, size, identity):
    if role in ("voxcpm_targets", "voxcpm_nears"):
        counts = {"explicit_supported": 4 if size == 8 else 12, "explicit_target_false_accepts": 0,
                  "spelling_supported": 0}
    else:
        engines = ({"a": {k: 6 for k in ipa.NAMED}, "b": {k: 6 for k in ipa.NAMED}}
                   if role == "scorer_blind" else {"voxcpm": {k: 6 if k in ipa.TARGETS else 2 for k in ipa.NAMED}})
        counts = {"own_supported": {k: sum(e[k] for e in engines.values()) for k in ipa.NAMED},
                  "by_engine": engines, "target_false_accepts": {"VOSEN": 0, "MERO": 0}}
    return dict(identity, schema="kws-final-ipa-gate-v1", role=role, batch_id=role + "-fixture",
                planned_rows=size, receipt_count=4*size, passed=True, counts=counts,
                design_sha256=ipa.digest(role + "-design"), evidence_sha256=ipa.digest(role + "-evidence"))


def formal_journal_fixture(root, groups, corpus, evidence):
    """Build separate producer-like records for two mother utterances per positive triplet."""
    explicit = {"mero": "M EH1 R OW0", "vosen": "V OW1 S AH0 N", "memo": "M EH1 M OW0",
                "nero": "N EH1 R OW0", "bosen-s": "B OW1 S AH0 N", "bosen-z": "B OW1 Z AH0 N"}
    plan = {"schema": "voxcpm-native-plan-v1", "role": "formal96", "batch_id": "formal-fixture",
            "runtime": {"gguf_sha256": "e" * 64}, "mothers": {}, "sources": {}, "rows": {}}
    seal = {"schema": "voxcpm-native-seal-v1", "mothers": {}, "rows": {}}
    for group in groups:
        family = group["voice_family"]
        lineage = group["lineage"]
        lineage["parent_ids"] = []
        plan["sources"][family] = {"source_group_id": group["source_group_id"], "role": group["role"],
                                   "origin": "synthetic", "pcm_sha256": lineage["reference_pcm_sha256"],
                                   "wav_sha256": ipa.digest(["wave", family]), "engine_package_sha256": lineage["engine_package_sha256"]}
    (root / "bases").mkdir()
    for index, (row, observed) in enumerate(zip(corpus["rows"], evidence["rows"], strict=True)):
        cell, family, ident = row["cell_id"], row["voice_family"], observed["id"]
        stem = cell.split("-")[0] if row["kind"] == "target" else cell
        speed = {1.08: "slow", 1.0: "normal", 0.92: "fast"}[row["length_scale"]]
        variant = "1" if speed == "normal" else "2"
        alias = family + "-" + stem + variant
        parent = ipa.digest(["mother", alias])[:32]
        source = plan["sources"][family]
        text = "{HH EY1} {" + explicit[stem] + "}." if stem in explicit else row["requested_text"]
        if parent not in plan["mothers"]:
            row["lineage"]["parent_ids"].append(parent)
            plan["mothers"][parent] = {"voice_family": family, "input_text": text, "prompt_pcm_sha256": source["pcm_sha256"],
                                       "reference_wav_sha256": source["wav_sha256"]}
            mother = root / "bases" / (alias + ".wav")
            with wave.open(str(mother), "wb") as wav:
                wav.setparams((1, 2, 44100, 19845, "NONE", "not compressed"))
                wav.writeframes(struct.pack("<h", 2000 + index) * 19845)
            seal["mothers"][parent] = {"mother_wav_sha256": v7.sha(mother.read_bytes())}
        row["base_id"] = alias
        row["base_wav_sha256"] = seal["mothers"][parent]["mother_wav_sha256"]
        plan["rows"][ident] = {"parent_id": parent, "speed": speed}
        seal["rows"][ident] = {"pcm_sha256": row["pcm_sha256"], "samples": row["pcm_samples"]}
        observed["native_source"] = {"voice_family": family, "role": row["role"], "source_group_id": row["source_group_id"],
                                     "parent_id": parent, "speed": speed, "mother_wav_sha256": row["base_wav_sha256"],
                                     "input_text_sha256": v7.sha(text.encode()), "reference_pcm_sha256": source["pcm_sha256"],
                                     "engine_package_sha256": source["engine_package_sha256"]}
    def pinned_file(name, obj):
        path = root / "native/formal96" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        data = (json.dumps(obj, indent=2) + "\n").encode()
        path.write_bytes(data)
        return v7.sha(data)
    plan_pin = pinned_file("PLAN.json", plan)
    seal["plan_sha256"] = plan_pin
    evidence["rows_sha256"] = ipa.digest(evidence["rows"])
    return {"plan_sha256": plan_pin, "seal_sha256": pinned_file("SEALED.json", seal)}


class V7AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.groups = []
        for index in range(8):
            role = "train" if index < 6 else "development"
            cls.groups.append({
                "source_group_id": "kokoro-voice-" + str(index),
                "source_speaker_id": "kokoro-voice-" + str(index),
                "source_speaker_index": index,
                "lineage": {"reference_origin":"synthetic", "reference_pcm_sha256":ipa.digest(["ref", index]),
                            "engine_package_sha256":ipa.digest("engine"), "parent_ids":[str(index)],
                            "rights_ref":"fixture"},
                "voice_family": "kokoro-82m-voice-" + str(1000 + index),
                "role": role,
            })
        cls.plan = {
            "execution_stage": "G2_SOURCE_GENERATION_AND_BLIND_OBSERVATION_ONLY",
            "source_count": 96,
            "candidate_ids": ["hey-vosen-v7", "hey-mero-v7"],
            "observer_providers": ["qwen", "whisper", "parakeet", "phoneme"],
            "source_role_counts": {"train": 6, "development": 2},
            "positive_min_samples": 6400,
            "positive_max_samples": 28672,
            "source_plan_sha256": "a" * 64,
            "recipe_sha256": "b" * 64,
            "training_allowed": False,
            "promotion_allowed": False,
            "new_kws_calls": 0,
            "optimizer_updates": 0,
        }
        cls.corpus, cls.evidence = cls.make_packet()
        formal_pins = formal_journal_fixture(cls.root, cls.groups, cls.corpus, cls.evidence)
        identity = {k: cls.evidence[k] for k in ipa.IDENTITY}
        cls.gates = {role: gate_fixture(role, size, identity) for role, size in ipa.GATES.items()}
        role_pins = {}
        for role, (mothers, rows) in ipa.NATIVE_SIZES.items():
            packet = cls.evidence if role == "formal96" else cls.gates[role]
            role_pins[role] = {key: ipa.digest([role, key]) for key in ipa.NATIVE_DIGESTS}
            if role == "formal96":
                role_pins[role] = formal_pins
            packet["native_acquisition"] = dict(role_pins[role], schema="voxcpm-native-binding-v1",
                                                role=role, batch_id=packet["batch_id"], gguf_sha256="e" * 64,
                                                mothers=mothers, rows=rows)
        cls.plan["final_ipa"] = dict(identity, formal_batch_id=cls.evidence["batch_id"], native_acquisition=role_pins,
                                     formal_evidence_sha256=ipa.digest(cls.evidence),
                                     model_gguf_sha256="e" * 64, source_lineage_sha256=ipa.digest(cls.groups),
                                     gates={k: ipa.digest(v) for k, v in cls.gates.items()})
        for role, gate in cls.gates.items():
            write_json(cls.root / "gates" / (role + ".json"), gate)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def make_packet(cls):
        rows = []
        evidence_rows = []
        for group in cls.groups:
            for cell_id, (text, requested_class, kind, raw_ipa, length_scale, labels) in v7.EXPECTED_CELLS.items():
                index = len(rows)
                samples = round(7200 * length_scale)
                pcm = struct.pack("<h", 1000 + index) * samples
                pcm_path = "source/audio/item-" + str(index) + "/audio-16k.pcm"
                wav_path = "source/audio/item-" + str(index) + "/audio-16k.wav"
                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, "wb") as stream:
                    stream.setparams((1, 2, 16000, samples, "NONE", "not compressed"))
                    stream.writeframes(pcm)
                wav = wav_buffer.getvalue()
                folder = cls.root / ("source/audio/item-" + str(index))
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "audio-16k.pcm").write_bytes(pcm)
                (folder / "audio-16k.wav").write_bytes(wav)
                row = {
                    **group,
                    "id": "item-" + str(index),
                    "request_sha256": "d" * 64,
                    "base_wav_sha256": v7.sha(wav),
                    "training_allowed": False,
                    "human_gold": False,
                    "cell_id": cell_id,
                    "requested_text": text,
                    "requested_class": requested_class,
                    "pronunciation_hypothesis": ("vosen-us-s-v7" if requested_class == 1 else
                                                 "mero-us-eh-v7" if requested_class == 2 else
                                                 "contrast-negative-v7" if kind == "contrast-negative" else
                                                 "ordinary-negative-v7"),
                    "kind": kind,
                    "length_scale": length_scale,
                    "raw_phonemes": raw_ipa,
                    "candidate_labels": labels,
                    "generation_status": "success",
                    "pcm_path": pcm_path,
                    "wav_path": wav_path,
                    "pcm_sha256": v7.sha(pcm),
                    "wav_sha256": v7.sha(wav),
                    "pcm_samples": samples,
                    "sample_rate": 16000,
                    "channels": 1,
                }
                rows.append(row)
                anonymous = f"{index+1:032x}"
                observed = ipa.condition(cell_id)
                packet = {"id": anonymous, "pcm_sha256": row["pcm_sha256"], "condition_id": observed,
                          "acoustic_id": "OTHER" if cell_id in ipa.OPEN_PHRASES else observed,
                          "open_condition_id": ipa.OPEN_PHRASES.get(cell_id), "receipt_sha256": {}}
                for provider in ipa.PROVIDERS:
                    paths = v7.observer_paths(provider, anonymous)
                    native = {"input": row["pcm_sha256"]}
                    write_json(cls.root / paths[0], {**native, "attempts": 1})
                    write_json(cls.root / paths[1], {**native, "native_return": True})
                    if provider == "phoneme":
                        fake_logits = struct.pack("<f", index)
                        (cls.root / paths[3]).write_bytes(fake_logits)
                        native.update(tokens=["x"], frame_ids=[4], logits_sha256=v7.sha(fake_logits))
                    else:
                        native["transcript"] = "unrelated spelling"
                    packet["receipt_sha256"][provider] = write_json(cls.root / paths[2], native)
                evidence_rows.append(packet)
        for provider in ipa.PROVIDERS:
            write_json(cls.root / "observations" / provider / "sealed.json",
                       {"rows": [{"id": r["id"], "input": r["pcm_sha256"], "capture": r["receipt_sha256"][provider]}
                                 for r in evidence_rows]})
        corpus = {
            "schema": v7.CORPUS_SCHEMA,
            "recipe_sha256": "b" * 64,
            "preflight_sha256": "c" * 64,
            "declared_count": 96,
            "valid_count": 96,
            "source_groups": cls.groups,
            "rows": rows,
            "human_gold": False,
        }
        evidence = {"schema": "kws-final-ipa-evidence-v1", "role": "formal96", "batch_id": "formal-fixture",
                    "protocol_sha256": ipa.REGISTRY_SHA256, "scorer_sha256": ipa.SCORER_SHA256,
                    "thresholds_sha256": "3"*64, "rows": evidence_rows, "rows_sha256": ipa.digest(evidence_rows)}
        return corpus, evidence

    def setUp(self):
        self.corpus = copy.deepcopy(self.corpus)
        self.evidence = copy.deepcopy(self.evidence)
        self.plan = copy.deepcopy(self.plan)
        self.gates = copy.deepcopy(self.gates)

    def test_whisper_identity_matches_locked_g2_observer_capture(self):
        self.assertEqual(v7.observer_identity("whisper"), {
            "recognizer_id": "whisper",
            "model_family": "whisper",
            "model_sha256": "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794",
            "decode_config_sha256": "decf60e4d24bb415c92c936a3adb0f51335f28b36dcf78f7ea7ab64f76c10ab4",
        })

    def test_exact_candidate_relative_manifests_and_split(self):
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates)
        self.assertTrue(result["summary"]["data_admitted"])
        self.assertFalse(result["summary"]["training_authorized"])
        for candidate in v7.CANDIDATES:
            manifest = result["candidate_manifests"][candidate]
            self.assertTrue(manifest["training_snapshot_allowed"])
            self.assertEqual(manifest["balanced_groups_by_role"], self.plan["source_role_counts"])
            self.assertEqual(len(manifest["rows"]), 96)
            self.assertEqual(manifest["ctc_token_ids"], [1, 2, 3])
            self.assertFalse(manifest["optimizer_allowed"])
            self.assertTrue(manifest["locked_test_sealed_from_training_and_mining"])
            self.assertTrue(all(not row["optimizer_allowed"] for row in manifest["rows"]))

    def r13_fixture(self, protocol=ipa.R13_SCORING_PROTOCOL_SHA256):
        """Schema-only custody fixtures; these are not generated or admitted G1 observations."""
        generation = "r17" if protocol == ipa.R17_SCORING_PROTOCOL_SHA256 else "r13"
        model = ipa.R17_SCORER_SHA256 if generation == "r17" else ipa.R13_SCORER_SHA256
        pin = self.plan["final_ipa"]
        pin.update(scorer_sha256=model,
                   scoring_protocol_sha256=protocol)
        ident = ipa.scoring_identity(pin)
        for packet in (*self.gates.values(), self.evidence):
            packet.update(ident)
        gate = self.gates["scorer_blind"]
        del gate["schema"], gate["evidence_sha256"]
        rows = [{"id": ipa.digest(["g1-fixture", i])[:32], "pcm_sha256": ipa.digest(["pcm", i])}
                for i in range(144)]
        design = dict(role="scorer_blind", batch_id=gate["batch_id"],
                      protocol_sha256=protocol,
                      rows=[{"id": r["id"], "engine": "a" if i < 72 else "b"} for i,r in enumerate(rows)])
        docs = {"DESIGN.json": design, "MANIFEST.json": {"sample_rate": 16000, "rows": rows},
                "ANONYMOUS.json": dict(schema="kws-contrast-pronunciation-"+generation+"-anonymous-v1",
                    formal_gate_authority=False, training_authority=False, rows=rows, n=144,
                    model_manifest_sha256=model, threshold_source="external-frozen")}
        raw = lambda value: json.dumps(value, sort_keys=True, indent=2).encode() + b"\n"
        hashes = {k: v7.sha(raw(v)) for k, v in docs.items()}
        docs["REGISTRATION.json"] = dict(protocol_sha256=protocol,
            scorer_sha256=model, worker_sha256=ipa.R13_WORKER_SHA256,
            training_authority=False, preregistered={"scorer_blind": {
                "batch_id": gate["batch_id"], "design_sha256": hashes["DESIGN.json"]}})
        hashes["REGISTRATION.json"] = v7.sha(raw(docs["REGISTRATION.json"]))
        docs["THRESHOLDS.json"] = dict(schema="kws-contrast-pronunciation-"+generation+"-calibration-v1",
            scorer=model, protocol_sha256=protocol,
            thresholds=dict.fromkeys(ipa.NAMED,0.0),
            source_registration_sha256=hashes["REGISTRATION.json"])
        hashes["THRESHOLDS.json"] = v7.sha(raw(docs["THRESHOLDS.json"]))
        pin["thresholds_sha256"] = hashes["THRESHOLDS.json"]
        for packet in (*self.gates.values(), self.evidence):
            packet["thresholds_sha256"] = pin["thresholds_sha256"]
        docs["ANONYMOUS.json"].update(thresholds_sha256=pin["thresholds_sha256"],
                                    manifest_sha256=hashes["MANIFEST.json"])
        if generation == "r17":
            scored = [score_row_fixture(row, sorted(ipa.NAMED)[(i%72)//6] if i%72 < 48 else "UNKNOWN")
                      for i,row in enumerate(rows)]
            final, upstream = r17_score_fixture(scored, hashes["MANIFEST.json"], pin["thresholds_sha256"])
            docs["ANONYMOUS.json"], docs["UPSTREAM_R13.json"] = json.loads(final), json.loads(upstream)
            hashes["UPSTREAM_R13.json"] = v7.sha(upstream)
        hashes["ANONYMOUS.json"] = v7.sha(raw(docs["ANONYMOUS.json"]))
        gate.update(anonymous_sha256=hashes["ANONYMOUS.json"], design_sha256=hashes["DESIGN.json"],
            source_manifest_sha256=hashes["MANIFEST.json"], source_registration_sha256=hashes["REGISTRATION.json"],
            worker_sha256=ipa.R13_WORKER_SHA256, target_non_target_denominator={k:132 for k in ipa.TARGETS},
            decisions={**gate["counts"]["own_supported"], "UNKNOWN":48})
        if generation == "r17":gate["upstream_anonymous_sha256"] = hashes["UPSTREAM_R13.json"]
        docs["GATE.json"] = gate
        hashes["GATE.json"] = v7.sha(raw(gate))
        docs["ADMISSION.json"] = dict(schema="kws-"+generation+"-g1-admission-v1", role="scorer_blind",
            next_roles=["voxcpm_targets", "voxcpm_nears"], gate_sha256=hashes["GATE.json"],
            **ipa.scoring_identity(pin), source_manifest_sha256=gate["source_manifest_sha256"],
            counts=gate["counts"], planned_rows=144, receipt_count=576, training_authority=False,
            **{k: str(i)*40+":research/fixture.json" for i,k in enumerate(
                ("registration_ref", "calibration_ref", "blind_result_ref"), 1)})
        if generation == "r17":docs["ADMISSION.json"]["upstream_anonymous_sha256"] = hashes["UPSTREAM_R13.json"]
        blobs = {k:raw(v) for k,v in docs.items()}
        pin["g1_files"] = {k:v7.sha(v) for k,v in blobs.items()}
        for role, packet in [(r,g) for r,g in self.gates.items() if r!="scorer_blind"] + [("formal96",self.evidence)]:
            binding = dict(schema="kws-"+generation+"-final-ipa-score-binding-v1",
                source_protocol_sha256=ipa.REGISTRY_SHA256, g1_admission_sha256=pin["g1_files"]["ADMISSION.json"],
                anonymous_sha256=ipa.digest([role,"anonymous"]), source_manifest_sha256=ipa.digest([role,"manifest"]),
                source_registration_sha256=ipa.digest("g2-registration"),
                design_sha256=packet.get("design_sha256",ipa.digest([role,"design"])), worker_sha256=ipa.R13_WORKER_SHA256)
            if generation == "r17":
                binding["upstream_anonymous_sha256"] = ipa.digest([role,"upstream"])
                if role == "formal96":
                    scored = [score_row_fixture(r,r["acoustic_id"],r["open_condition_id"]) for r in packet["rows"]]
                    final, upstream = r17_score_fixture(scored,binding["source_manifest_sha256"],pin["thresholds_sha256"])
                    binding.update(anonymous_sha256=v7.sha(final),upstream_anonymous_sha256=v7.sha(upstream))
                    folder=self.root/"scoring/r17";folder.mkdir(parents=True,exist_ok=True)
                    (folder/"ANONYMOUS.json").write_bytes(final)
                    (folder/"UPSTREAM_R13.json").write_bytes(upstream)
            packet[generation+"_binding"] = binding
        pin["gates"] = {k:ipa.digest(v) for k,v in self.gates.items()}
        pin["formal_evidence_sha256"] = ipa.digest(self.evidence)
        for name, data in blobs.items():
            path = self.root/"g1"/generation/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return blobs

    def test_r13_native_gate_and_raw_lock_reach_formal_admission_without_training(self):
        blobs = self.r13_fixture()
        self.assertNotEqual(ipa.digest(json.loads(blobs["THRESHOLDS.json"])),
                            self.plan["final_ipa"]["thresholds_sha256"])
        result = v7.build_admission(self.corpus, self.evidence, self.root,
                                   profile=PROFILE, plan=self.plan, gates=self.gates)
        self.assertTrue(result["summary"]["data_admitted"])
        self.assertFalse(result["summary"]["training_authorized"])
        self.assertTrue(all(not m["optimizer_allowed"] for m in result["candidate_manifests"].values()))

    def test_r13_wrong_generation_or_synthetic_legacy_gate_is_rejected_after_rehash(self):
        self.r13_fixture()
        for field, value in (("protocol_sha256",ipa.REGISTRY_SHA256), ("scorer_sha256",ipa.SCORER_SHA256),
                             ("schema","kws-final-ipa-gate-v1"), ("evidence_sha256","e"*64),
                             ("worker_sha256","f"*64), ("target_non_target_denominator",{"MERO":131,"VOSEN":132})):
            with self.subTest(field=field):
                gates, reg = copy.deepcopy(self.gates), copy.deepcopy(self.plan["final_ipa"])
                gates["scorer_blind"][field]=value
                reg["gates"]["scorer_blind"]=ipa.digest(gates["scorer_blind"])
                with self.assertRaises(ValueError): ipa.verify_gates(gates,reg)

    def test_r13_receipt_and_raw_threshold_bytes_cannot_be_rebound(self):
        blobs=self.r13_fixture()
        bad=dict(blobs); bad["THRESHOLDS.json"]+=b" "
        with self.assertRaisesRegex(ValueError,"G1_RAW_BYTES"):
            ipa.verify_r13_g1_files(bad,self.gates,self.plan["final_ipa"])
        receipt=json.loads(blobs["ADMISSION.json"]); receipt["gate_sha256"]="f"*64
        bad=dict(blobs); bad["ADMISSION.json"]=json.dumps(receipt).encode()
        reg=copy.deepcopy(self.plan["final_ipa"]); reg["g1_files"]["ADMISSION.json"]=v7.sha(bad["ADMISSION.json"])
        with self.assertRaisesRegex(ValueError,"INTAKE_RECEIPT"):
            ipa.verify_r13_g1_files(bad,self.gates,reg)
        gate=copy.deepcopy(self.gates["voxcpm_targets"]); gate["r13_binding"]["g1_admission_sha256"]="f"*64
        with self.assertRaisesRegex(ValueError,"R13_SCORE_BINDING"):
            ipa.verify_r13_score_binding(gate,self.plan["final_ipa"])

    def test_r17_original_bytes_rejection_only_cuts_and_exact_generation_are_required(self):
        blobs=self.r13_fixture(ipa.R17_SCORING_PROTOCOL_SHA256)
        reg=self.plan["final_ipa"]; gate=self.gates["scorer_blind"]
        cuts=json.loads(blobs["THRESHOLDS.json"])["thresholds"]
        ipa.verify_r13_g1_files(blobs,self.gates,reg)
        with self.assertRaisesRegex(ValueError,"RAW_BYTES"):
            ipa.verify_r17_anonymous(blobs["ANONYMOUS.json"],blobs["UPSTREAM_R13.json"]+b" ",gate,reg,cuts)
        corruptions = [
            lambda final,original: final.update(upstream_scores_bytes=0),
            lambda final,original: final.update(schema="kws-contrast-pronunciation-r13-anonymous-v1"),
            lambda final,original: original.update(thresholds_sha256="e"*64),
            lambda final,original: original["rows"][0].update(pcm_sha256="e"*64),
            lambda final,original: final["rows"][0].update(cut_outcomes=["MERO","MERO"]),
            lambda final,original: final["rows"][0]["r17"]["rejects"].update(BOSEN_S=True),
            lambda final,original: final["rows"][0].update(decision="MERO",research_decision="MERO"),
        ]
        for index,change in enumerate(corruptions):
            with self.subTest(index=index):
                final,original=(json.loads(blobs[k]) for k in ("ANONYMOUS.json","UPSTREAM_R13.json"))
                change(final,original)
                upstream=v7.canonical(original);binding=dict(gate,upstream_anonymous_sha256=v7.sha(upstream))
                final["upstream_scores_sha256"]=binding["upstream_anonymous_sha256"]
                if index!=0:final["upstream_scores_bytes"]=len(upstream)
                data=v7.canonical(final);binding["anonymous_sha256"]=v7.sha(data)
                with self.assertRaisesRegex(ValueError,"FINAL_IPA_R17"):
                    ipa.verify_r17_anonymous(data,upstream,binding,reg,cuts)
        for protocol in ipa.R13_SCORING_PROTOCOLS:
            wrong=dict(reg,scoring_protocol_sha256=protocol)
            with self.assertRaisesRegex(ValueError,"SCORING_ROUND"):
                ipa.verify_r13_g1_files(blobs,self.gates,wrong)

    def test_r17_packet_inventory_snapshots_and_checked_runtime_keep_training_closed(self):
        self.r13_fixture(ipa.R17_SCORING_PROTOCOL_SHA256)
        self.packet_entry_and_reviewed_release(r13=True)
        pin=self.plan["final_ipa"]
        source=self.root/"scoring/r17/UPSTREAM_R13.json"
        raw=source.read_bytes()
        try:
            source.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError,"MEMBER_SHA256_MISMATCH"):
                v7.build_admission(self.corpus,self.evidence,self.root,profile=PROFILE,plan=self.plan,gates=self.gates)
        finally:source.write_bytes(raw)
        self.assertEqual(ipa.g1_directory(pin),"g1/r17")
        self.assertFalse(v7trainer.load_plan()["enabled"])

    def test_missing_or_wrong_native_receipt_prevents_formal_batch_admission(self):
        self.evidence["rows"][0]["receipt_sha256"]["whisper"] = "f" * 64
        self.evidence["rows_sha256"] = ipa.digest(self.evidence["rows"])
        self.plan["final_ipa"]["formal_evidence_sha256"] = ipa.digest(self.evidence)
        with self.assertRaisesRegex(ValueError, "NATIVE_ROSTER_SEAL"):
            v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates)

    def test_missing_or_rebound_native_batch_rejected_even_after_rehashing(self):
        for role in ipa.NATIVE_SIZES:
            for field, value in ((None, None), ("mothers", True), ("rows", 0), ("role", "diagnostic"),
                                 ("gguf_sha256", "9" * 64), ("plan_sha256", "8" * 64), ("seal_sha256", "7" * 64)):
                with self.subTest(role=role, field=field):
                    gates = copy.deepcopy(self.gates)
                    formal = copy.deepcopy(self.evidence)
                    packet = formal if role == "formal96" else gates[role]
                    if field is None:
                        del packet["native_acquisition"]
                    else:
                        packet["native_acquisition"][field] = value
                    registration = copy.deepcopy(self.plan["final_ipa"])
                    if role == "formal96":
                        registration["formal_evidence_sha256"] = ipa.digest(formal)
                        with self.assertRaisesRegex(ValueError, "FINAL_IPA_NATIVE_ACQUISITION"):
                            ipa.verify_formal(formal, self.corpus["rows"], registration)
                    else:
                        registration["gates"][role] = ipa.digest(packet)
                        with self.assertRaisesRegex(ValueError, "FINAL_IPA_NATIVE_ACQUISITION"):
                            ipa.verify_gates(gates, registration)

    def test_incomplete_or_wrong_gate_rejected_even_with_consistent_digest(self):
        for mutate in (lambda r: r.update(receipt_count=48), lambda r: r.update(role="formal96"),
                       lambda r: r.update(protocol_sha256="f"*64),
                       lambda r: r["counts"]["by_engine"]["a"].update(MERO=3),
                       lambda r: r["counts"]["target_false_accepts"].update(MERO=1)):
            with self.subTest(mutate=mutate):
                gates = copy.deepcopy(self.gates)
                mutate(gates["scorer_blind"])
                registration = copy.deepcopy(self.plan["final_ipa"])
                registration["gates"]["scorer_blind"] = ipa.digest(gates["scorer_blind"])
                with self.assertRaises(ValueError):
                    ipa.verify_gates(gates, registration)

    def test_failed_or_uncertain_pronunciation_is_zero_weight_for_both_candidates(self):
        self.evidence["rows"][0]["acoustic_id"] = "VOZEN"
        self.evidence["rows"][1]["acoustic_id"] = "UNKNOWN"
        self.evidence["rows_sha256"] = ipa.digest(self.evidence["rows"])
        self.plan["final_ipa"]["formal_evidence_sha256"] = ipa.digest(self.evidence)
        joined = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE,
                                    plan=self.plan, gates=self.gates)
        for manifest in joined["candidate_manifests"].values():
            for row in manifest["rows"][:2]:
                self.assertEqual((row["research_class"], row["training_weight"]), (None, 0.0))
        self.assertFalse(joined["candidate_manifests"]["VOSEN"]["training_snapshot_allowed"])

    def test_other_brand_phrase_is_candidate_relative_cross_trigger_negative(self):
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates)
        rows_vosen = {row["cell_id"]: row for row in result["candidate_manifests"]["VOSEN"]["rows"]}
        rows_mero = {row["cell_id"]: row for row in result["candidate_manifests"]["MERO"]["rows"]}
        self.assertEqual(rows_vosen["vosen-slow"]["research_class"], 1)
        self.assertEqual(rows_vosen["mero-slow"]["research_class"], 0)
        self.assertEqual(rows_mero["mero-slow"]["research_class"], 1)
        self.assertEqual(rows_mero["vosen-slow"]["research_class"], 0)
        self.assertEqual(rows_vosen["mero-slow"]["reason"], "OTHER_BRAND_CROSS_TRIGGER_NEGATIVE")

    def test_development_never_enters_optimizer_and_reserved_roles_are_absent(self):
        result = v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates)
        for candidate in v7.CANDIDATES:
            for row in result["candidate_manifests"][candidate]["rows"]:
                if row["role"] == "train":
                    self.assertTrue(row["training_eligible"])
                    self.assertFalse(row["optimizer_allowed"])
                else:
                    self.assertFalse(row["training_eligible"])
                    self.assertFalse(row["optimizer_allowed"])
                    self.assertIsNone(row["training_class"])
                    self.assertEqual(row["training_weight"], 0.0)

    def test_shared_spelling_and_ordinary_open_conditions_require_own_acoustic_support(self):
        for cell, heard, open_id, expected in [
            ("bosen-s", "BOSEN_Z", None, "unknown"), ("bosen-z", "BOSEN_Z", None, "silver"),
            ("mero-normal", "MIRO", None, "unknown"), ("vosen-normal", "VOZEN", None, "unknown"),
            ("hello", "OTHER", "GOOD_MORNING", "unknown"), ("morning", "OTHER", "GOOD_MORNING", "silver"),
            ("hello", "UNKNOWN", None, "unknown")]:
            self.assertEqual(ipa.decision(cell, "VOSEN", {"acoustic_id":heard, "open_condition_id":open_id})[0],
                             expected)

    def test_every_train_dev_input_uses_the_same_inclusive_sample_window(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for n in (6399, 6400, 28672, 28673, 32000):
                pcm = b"\0\0" * n
                with wave.open(str(root / "sample.wav"), "wb") as stream:
                    stream.setparams((1, 2, 16000, n, "NONE", "not compressed"))
                    stream.writeframes(pcm)
                (root / "sample.pcm").write_bytes(pcm)
                row = dict(pcm_path="sample.pcm", wav_path="sample.wav", pcm_sha256=v7.sha(pcm),
                           wav_sha256=v7.sha((root / "sample.wav").read_bytes()), sample_rate=16000,
                           channels=1, kind="ordinary-negative", pcm_samples=n)
                for reader in (v7.verify_pcm, v7trainer.read_pcm):
                    with self.subTest(samples=n, reader=reader.__name__):
                        if 6400 <= n <= 28672:
                            self.assertEqual(reader(row, root), pcm)
                        else:
                            with self.assertRaisesRegex(ValueError, "MODEL_INPUT_GEOMETRY"):
                                reader(row, root)

    def test_tempo_derivatives_alone_do_not_balance_a_positive_group(self):
        for row in self.corpus["rows"][:3]:
            row["base_wav_sha256"] = self.corpus["rows"][0]["base_wav_sha256"]
        with self.assertRaisesRegex(ValueError, "FORMAL_NATIVE_FAMILY_PARENT_JOIN"):
            v7.build_admission(self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates)

    def test_rehashed_formal_metadata_cannot_reassign_observed_pcm(self):
        for attack in ("swap_corpus_groups", "swap_native_and_corpus", "swap_speeds", "plain_phrases",
                       "missing_source", "reused_parent", "cloned_reference", "wrong_split", "group_parent_roster"):
            with self.subTest(attack=attack):
                corpus, evidence, plan = copy.deepcopy((self.corpus, self.evidence, self.plan))
                rows, observed = corpus["rows"], evidence["rows"]
                # The same cell in an independent development group has identical intent.
                left, right = (0, 72)
                if attack in ("swap_corpus_groups", "swap_native_and_corpus", "swap_speeds", "plain_phrases"):
                    if attack == "swap_speeds":
                        right = 1
                    if attack == "plain_phrases":
                        left, right = 10, 11
                    for key in ("pcm_sha256", "wav_sha256", "pcm_path", "wav_path", "pcm_samples", "base_id", "base_wav_sha256"):
                        rows[left][key], rows[right][key] = rows[right][key], rows[left][key]
                    if attack == "swap_native_and_corpus":
                        observed[left]["native_source"], observed[right]["native_source"] = (
                            observed[right]["native_source"], observed[left]["native_source"])
                elif attack == "missing_source":
                    del observed[left]["native_source"]
                elif attack == "reused_parent":
                    observed[left]["native_source"]["parent_id"] = observed[right]["native_source"]["parent_id"]
                elif attack == "cloned_reference":
                    observed[left]["native_source"]["reference_pcm_sha256"] = observed[right]["native_source"]["reference_pcm_sha256"]
                elif attack == "wrong_split":
                    observed[left]["native_source"]["role"] = "development"
                else:
                    corpus["source_groups"][0]["lineage"]["parent_ids"].pop()
                    plan["final_ipa"]["source_lineage_sha256"] = ipa.digest(corpus["source_groups"])
                evidence["rows_sha256"] = ipa.digest(observed)
                plan["final_ipa"]["formal_evidence_sha256"] = ipa.digest(evidence)
                with self.assertRaisesRegex(ValueError, "FORMAL_NATIVE_"):
                    v7.build_admission(corpus, evidence, self.root, profile=PROFILE, plan=plan, gates=self.gates)

    def test_formal_journals_require_the_original_registered_file_bytes(self):
        from shutil import copytree
        for altered in ("PLAN.json", "SEALED.json"):
            with self.subTest(file=altered), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                copytree(self.root / "native", root / "native")
                path = root / "native/formal96" / altered
                # Reformatting preserves the JSON object, including every ordinary evidence hash.
                path.write_bytes(v7.canonical(json.loads(path.read_bytes())))
                with self.assertRaisesRegex(ValueError, "MEMBER_SHA256_MISMATCH"):
                    v7.build_admission(self.corpus, self.evidence, root, profile=PROFILE, plan=self.plan, gates=self.gates)

    def test_packet_entry_and_reviewed_release_use_independent_hashes(self):
        self.packet_entry_and_reviewed_release()

    def test_r13_packet_inventory_snapshots_and_checked_runtime_reach_training_guard(self):
        self.r13_fixture()
        self.packet_entry_and_reviewed_release(r13=True)

    def packet_entry_and_reviewed_release(self, r13=False, expected_snapshot_rows=96):
        from contextlib import redirect_stdout
        from shutil import copytree
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            packet = root / "packet"
            copytree(self.root, packet)
            train_plan = v7trainer.load_plan()
            bundle = copy.deepcopy(train_plan["source_bundle"])
            run = {"repository": v7trainer.REPO, "run_id": "100", "commit": "3" * 40,
                   "parent": "2" * 40, "attempt": 1}
            mode = "research-uint32-seed-native-token-plan" if r13 else "research-uint32-seed"
            bundle.update(status="BOUND", source_run=run, donor_reference=ipa.digest(self.groups), source_plan_sha256=self.plan["source_plan_sha256"],
                          runtime_mode=mode, tts_binary_sha256="5" * 64, model_gguf_sha256=self.plan["final_ipa"]["model_gguf_sha256"])
            self.plan["source_bundle"] = bundle
            model = bundle["model"]
            prep = {"model_repository": model["repository"], "model_revision": model["revision"],
                    "model_files_sha256": model["files"], "model_license": model["license"],
                    "quantization": model["quantization"], "training_allowed": False,
                    "model_python_repository": bundle["model_python"]["repository"],
                    "model_python_commit": bundle["model_python"]["commit"],
                    "model_python_audio_vae_sha256": bundle["model_python"]["audio_vae_sha256"],
                    "converter_script_sha256": "9be782fc1908f0d4a733005b2534f927ad1e02a0af97b5581a61cc6077a9e84c",
                    "model_gguf_sha256": bundle["model_gguf_sha256"], "tts_binary_sha256": bundle["tts_binary_sha256"],
                    "runtime_mode":mode, "upstream_tts_source_sha256":v7trainer.UPSTREAM_TTS_SOURCE_SHA256,
                    **v7trainer.RUNTIME_VARIANTS[mode]}
            for prefix, key in (("runtime", "generator"), ("converter", "converter")):
                prep.update({prefix + "_" + k: bundle[key][k] for k in ("repository", "commit", "license")})
            prep_raw = v7.canonical(prep)
            (packet / "MODEL_PREPARATION.json").write_bytes(prep_raw)
            self.corpus.update(
                {k: bundle[k] for k in ("generator", "converter", "model_python", "model", "donor_reference")})
            self.corpus.update(
                training_allowed=False, independent_human_speaker_identity_claimed=False,
                calibration_locked_reference_bytes_opened=False, run=run, candidate_ids=self.plan["candidate_ids"],
                observers=self.plan["observer_providers"], source_plan_sha256=self.plan["source_plan_sha256"],
                model_preparation_sha256=v7.sha(prep_raw), model_gguf_sha256=prep["model_gguf_sha256"],
                tts_binary_sha256=prep["tts_binary_sha256"], runtime_mode=mode)
            for row in self.corpus["rows"]:
                base_id = row["base_id"]
                wav = (packet / "bases" / (base_id + ".wav")).read_bytes()
                native = {"base_id": base_id, "donor_id": row["source_group_id"], "donor_role": row["role"],
                          "requested_text": row["requested_text"], "base_wav_sha256": v7.sha(wav),
                          "base_wav_bytes": len(wav), "native_attempts": 1, "native_returned": True,
                          "model_path_sha256": prep["model_gguf_sha256"], "runtime_commit": bundle["generator"]["commit"]}
                native.update(reference_pcm_sha256=row["lineage"]["reference_pcm_sha256"],
                              input_mode="spelling" if row["kind"] == "ordinary-negative" else "explicit",
                              input_token_ids=[14, 32, 4], runtime_mode=mode,
                              tts_binary_sha256=bundle["tts_binary_sha256"], seed=700,
                              native_decode_stderr_line='V7_DECODE {"seed":700,"target_tokens":7,"max_frames":80,'
                              '"generated_frames":17,"stop_step":16,"reached_frame_limit":false,"stop_ignored":false}')
                if r13:
                    native.update(conditioning_token_ids=[11,14,32,4,101],token_plan_sha256="6"*64,
                        native_decode_stderr_line='V7_DECODE {"seed":700,"target_tokens":3,"max_frames":28,'
                        '"generated_frames":17,"stop_step":16,"reached_frame_limit":false,"stop_ignored":false}',
                        native_token_input_stderr_line='V7_TOKEN_INPUT '+json.dumps({
                            "schema":"voxcpm-research-checked-input-v1","target_ids":[14,32,4],
                            "conditioning_ids":[11,14,32,4,101],"token_plan_sha256":"6"*64}))
                (packet / "bases" / (base_id + ".returned.json")).write_bytes(v7.canonical(native))
            for name, value in (("CORPUS_MANIFEST", self.corpus), ("EXECUTION_PLAN", self.plan),
                                ("FINAL_IPA_EVIDENCE", self.evidence)):
                (packet / (name + ".json")).write_bytes(v7.canonical(value))
            for role, value in self.gates.items():
                (packet/"gates"/(role+".json")).write_bytes(v7.canonical(value))
            files = []
            for path in sorted(p for p in packet.rglob("*") if p.is_file()):
                raw = path.read_bytes()
                files.append({"path":path.relative_to(packet).as_posix(),"bytes":len(raw),"sha256":v7.sha(raw)})
            (packet / "FILES.json").write_bytes(v7.canonical({"schema":"english-kws-dual-track-v7-files-v1",
                                                               "files": files}))
            with redirect_stdout(io.StringIO()):
                gate = v7cli.run(packet, root / "admission", root / "snapshots",
                                 registration_sha256=ipa.digest(self.plan["final_ipa"]))
            self.assertTrue(gate["data_admitted"])
            self.assertFalse(gate["training_authorized"])
            self.assertEqual(gate["source_contract"]["model_preparation_sha256"], v7.sha(prep_raw))

            confirmation = root / "admission" / "TRAINING_CONFIRMATION.json"
            receipt = json.loads(confirmation.read_bytes())
            release = {"final_ipa":self.plan["final_ipa"], "runtime_mode":mode, "tts_binary_sha256":bundle["tts_binary_sha256"],
                       "confirmation_receipt_sha256":v7.sha(confirmation.read_bytes()),
                       "packet_files_sha256":gate["packet_files_manifest_sha256"],
                       "snapshots":{k:v7.sha((root/"snapshots"/k/"SNAPSHOT.json").read_bytes())
                                    for k in v7.CANDIDATES}}
            train_plan.update(enabled=True, status="READY_FOR_MULTISOURCE_G3", source_bundle=bundle,
                              next_main_before="6"*40, research_release=release,
                              source_plan_sha256=self.plan["source_plan_sha256"])
            train_plan["execution"]["enabled"] = True
            v7trainer.validate_training_plan(train_plan)
            v7trainer.verify_confirmation(confirmation, release)
            env = {"GITHUB_ACTIONS":"true","GITHUB_REPOSITORY":v7trainer.REPO,"GITHUB_EVENT_NAME":"push",
                   "GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_SHA":"7"*40,"GITHUB_RUN_ID":"200"}
            event = {"before":"6"*40, "after":"7"*40, "ref":"refs/heads/main", "forced":False,
                     "deleted":False, "repository":{"full_name":v7trainer.REPO,"private":False}}
            self.assertEqual(v7trainer.guard(train_plan, env, event)["run_id"], 200)
            for candidate in v7.CANDIDATES:
                manifest, _ = v7trainer.verify_training_snapshot(root / "snapshots" / candidate, candidate, train_plan)
                self.assertEqual(len(manifest["rows"]), expected_snapshot_rows)
            release["snapshots"]["MERO"] = release["snapshots"]["VOSEN"]
            with self.assertRaisesRegex(ValueError, "REGISTERED_SOURCE_PACKET_AND_SNAPSHOT"):
                v7trainer.verify_training_snapshot(root / "snapshots" / "MERO", "MERO", train_plan)
            receipt["gates"]["voxcpm_confirmation"]["receipt_count"] = 48
            confirmation.write_bytes(v7.canonical(receipt))
            with self.assertRaisesRegex(ValueError, "CONFIRMED_NEW_SYNTHETIC_ONLY_BATCH_REQUIRED"):
                v7trainer.verify_confirmation(confirmation, release)
            native["seed"] = 701
            with self.assertRaisesRegex(ValueError, "ACTUAL_SEEDED_CLI_GENERATION_FACTS"):
                v7cli.verify_native_mode(native, self.corpus)
            native["runtime_mode"] = "upstream-random-device"
            original = dict(self.corpus, runtime_mode="upstream-random-device")
            with self.assertRaisesRegex(ValueError, "UPSTREAM_RUNTIME_HAS_NO_SEED_RECEIPT"):
                v7cli.verify_native_mode(native, original)
            native.update(seed=None, native_decode_stderr_line=None)
            v7cli.verify_native_mode(native, original)
            self.corpus["converter"] = self.corpus["model_python"]
            (packet / "CORPUS_MANIFEST.json").write_bytes(v7.canonical(self.corpus))
            with self.assertRaisesRegex(ValueError, "CORPUS_PROVENANCE_IDENTITY"):
                v7cli.run(packet, root / "bad", registration_sha256=ipa.digest(self.plan["final_ipa"]))
            self.assertFalse((root / "bad").exists())
            self.corpus["converter"] = bundle["converter"]
            prep["converter_script_sha256"] = "0" * 64
            raw = v7.canonical(prep)
            (packet / "MODEL_PREPARATION.json").write_bytes(raw)
            self.corpus["model_preparation_sha256"] = v7.sha(raw)
            (packet / "CORPUS_MANIFEST.json").write_bytes(v7.canonical(self.corpus))
            with self.assertRaisesRegex(ValueError,"MODEL_PREPARATION_PIN_MISMATCH"):
                v7cli.run(packet, root / "bad", registration_sha256=ipa.digest(self.plan["final_ipa"]))
            self.assertFalse((root / "bad").exists())

    def test_invalid_positive_geometry_is_rejected(self):
        row = copy.deepcopy(self.corpus["rows"][0])
        pcm = struct.pack("<400h", *([1000] * 400))
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as stream:
            stream.setparams((1, 2, 16000, 400, "NONE", "not compressed"))
            stream.writeframes(pcm)
        wav = wav_buffer.getvalue()
        folder = self.root / "source/audio/short-positive"
        folder.mkdir(parents=True, exist_ok=True)
        pcm_path = folder / "audio-16k.pcm"
        wav_path = folder / "audio-16k.wav"
        pcm_path.write_bytes(pcm)
        wav_path.write_bytes(wav)
        row.update(pcm_path="source/audio/short-positive/audio-16k.pcm",
                   wav_path="source/audio/short-positive/audio-16k.wav",
                   pcm_samples=400, pcm_sha256=v7.sha(pcm), wav_sha256=v7.sha(wav))
        with self.assertRaisesRegex(ValueError, "MODEL_INPUT_GEOMETRY"):
            v7.verify_pcm(row, self.root)

    def test_admission_cli_readiness_builder_emits_candidate_hashes_and_tier_counts(self):
        corpus = copy.deepcopy(self.corpus)
        corpus["run"] = {
            "repository": "jiying2007/kws-data",
            "run_id": "46000882374",
            "sha": "5902f1f8d4fdc8096a864eb5d814c253d6f58ff2",
            "event": "push",
            "ref": "refs/heads/main",
            "attempt": "1",
        }
        joined = v7.build_admission(corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates)
        gate = v7cli.build_readiness(joined, {
            "files_manifest_sha256": "a" * 64,
            "file_count": 723,
            "verified_bytes": 123456,
        })
        self.assertTrue(gate["data_admitted"])
        self.assertFalse(gate["training_authorized"])
        self.assertEqual(gate["source_run"]["run_id"], "46000882374")
        for candidate in v7.CANDIDATES:
            item = gate["candidate_manifests"][candidate]
            self.assertTrue(item["training_snapshot_allowed"])
            self.assertEqual(item["balanced_groups_by_role"], self.plan["source_role_counts"])
            self.assertEqual(sum(item["tier_counts"].values()), 96)
            self.assertEqual(len(item["sha256"]), 64)

    def test_training_snapshots_contain_only_candidate_train_and_development_bytes(self):
        corpus = copy.deepcopy(self.corpus)
        source_plan_sha256 = self.plan["source_plan_sha256"]
        training_plan = v7trainer.load_plan()
        training_plan["source_plan_sha256"] = source_plan_sha256
        source_run = {
            "repository": "jiying2007/kws-data",
            "run_id": "46000882374",
            "commit": "f" * 40,
            "parent": training_plan["next_main_before"],
            "attempt": 1,
            "source_bundle_sha256": source_plan_sha256,
        }
        corpus["run"] = source_run
        evidence = copy.deepcopy(self.evidence)
        reserved = {group["source_group_id"] for group in self.groups
                    if group["role"] in ("calibration", "locked-test")}
        for row in corpus["rows"]:
            if row["source_group_id"] not in reserved:
                continue
            for key in ("pcm_path", "wav_path"):
                path = self.root / row[key]
                if path.exists():
                    path.unlink()
        joined = v7.build_admission(
            corpus, evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates,
            open_roles=("train", "development"))
        identity = {
            "files_manifest_sha256": "a" * 64,
            "file_count": 723,
            "verified_bytes": 123456,
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "snapshots"
            snapshots = v7cli.build_training_snapshots(self.root, root, joined, identity)
            self.assertEqual(set(snapshots), set(v7.CANDIDATES))
            for candidate in v7.CANDIDATES:
                directory = root / candidate
                snapshot = json.loads((directory / "SNAPSHOT.json").read_bytes())
                manifest = json.loads((directory / "MANIFEST.json").read_bytes())
                files = json.loads((directory / "FILES.json").read_bytes())
                self.assertEqual(snapshot["candidate"], candidate)
                self.assertEqual(snapshot["role_counts"], {"train": 6, "development": 2})
                self.assertFalse(snapshot["calibration_audio_included"])
                self.assertFalse(snapshot["locked_test_audio_included"])
                self.assertFalse(snapshot["calibration_labels_included"])
                self.assertFalse(snapshot["locked_test_labels_included"])
                self.assertEqual({row["role"] for row in manifest["rows"]},
                                 {"train", "development"})
                self.assertEqual(len(manifest["source_groups"]), 8)
                self.assertTrue(all("evidence_refs" not in row for row in manifest["rows"]))
                self.assertTrue(all("locked" not in item["path"].lower()
                                    and "calibration" not in item["path"].lower()
                                    for item in files["files"]))
                self.assertEqual(snapshot["file_count"], len(files["files"]))
                self.assertEqual(snapshot["files_manifest_sha256"],
                                 v7.sha((directory / "FILES.json").read_bytes()))
                self.assertEqual(snapshot["manifest_sha256"],
                                 v7.sha((directory / "MANIFEST.json").read_bytes()))
                self.assertFalse((directory / "MACHINE_EVIDENCE.json").exists())
                self.assertFalse((directory / "CORPUS_MANIFEST.json").exists())

                # Exercise the real admission -> candidate snapshot -> trainer
                # verifier handoff with the exact source identity, not only JSON shape.
                verified, identity = v7trainer.verify_training_snapshot(
                    directory, candidate, training_plan)
                self.assertEqual(verified["candidate"], candidate)
                self.assertEqual(len(verified["rows"]), 96)
                self.assertEqual(identity["training_rows"], 72)
                self.assertEqual(identity["development_rows"], 24)
                self.assertEqual(identity["source_run"], source_run)
                self.assertEqual(identity["role_counts"], {"train": 6, "development": 2})
                other_candidate = "MERO" if candidate == "VOSEN" else "VOSEN"
                with self.assertRaisesRegex(ValueError, "EXACT_CANDIDATE_TRAIN_DEV_SNAPSHOT"):
                    v7trainer.verify_training_snapshot(directory, other_candidate, training_plan)

    def test_g3_admission_roles_are_strictly_train_dev_only(self):
        with self.assertRaisesRegex(ValueError, "AUTHORIZED_ADMISSION_ROLES"):
            v7.build_admission(
                self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates,
                open_roles=("train", "development", "calibration"))
        result = v7.build_admission(
            self.corpus, self.evidence, self.root, profile=PROFILE, plan=self.plan, gates=self.gates,
            open_roles=("train", "development"))
        for candidate in v7.CANDIDATES:
            manifest = result["candidate_manifests"][candidate]
            self.assertEqual(manifest["balanced_groups_by_role"],
                             {"train": 6, "development": 2})
            self.assertTrue(all(row["role"] in ("train", "development")
                                for row in manifest["rows"]))
            self.assertTrue(all("pcm_path" in row and "wav_path" in row
                                for row in manifest["rows"]))

    def test_new_entry_rejects_legacy_machine_evidence_at_the_input_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            packet = Path(temp) / "packet"
            packet.mkdir()
            write_json(packet / "CORPUS_MANIFEST.json", self.corpus)
            write_json(packet / "MACHINE_EVIDENCE.json", {"schema":"legacy", "rows":[]})
            with self.assertRaisesRegex(ValueError, "REGULAR_INPUT_JSON"):
                v7cli.run(packet, Path(temp) / "output")

    def test_training_or_promotion_cannot_be_enabled_by_plan(self):
        self.plan["training_allowed"] = True
        with self.assertRaisesRegex(ValueError, "G2_CANNOT_AUTHORIZE_TRAINING_OR_PROMOTION"):
            v7.validate_plan(self.plan, PROFILE)


class B58CustodyTests(unittest.TestCase):
    def setUp(self):
        self.b = v7cli.b58
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.packet = self.root / "packet"
        self.packet.mkdir()
        self.output = self.root / "admitted"
        self.result = (ROOT / "tests/fixtures/b58/blind-result.json").read_bytes()

    def test_registered_public_failure_does_not_become_training_confirmation(self):
        published = self.b.document(self.result, self.b.BLIND_RESULT)
        gate = published["gate"]
        self.assertEqual(ipa.digest(gate), published["gate_canonical_sha256"])
        self.assertEqual(gate["receipt_count"], 576)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["counts"]["target_false_accepts"], {"MERO": 0, "VOSEN": 1})
        edited = self.result.replace(b'"passed": false', b'"passed": true')
        with self.assertRaisesRegex(ValueError, "PUBLIC_BYTES_CHANGED"):
            self.b.document(edited, self.b.BLIND_RESULT)
        with self.assertRaisesRegex(ValueError, "PUBLIC_BLIND_RESULT_REQUIRED"):
            self.b.public_blind(self.root, "a" * 40, self.b.sha(edited))

    def test_public_summary_cannot_replace_four_raw_batches(self):
        (self.packet / "GATE.json").write_bytes(self.result)
        with self.assertRaisesRegex(ValueError, "PRIVATE_G1_INPUTS_REQUIRED"):
            v7cli.run(self.packet, self.output, producer_repo=self.root, registration_sha256=self.b.REGISTRATION)
        self.assertFalse(self.output.exists())

    def test_unknown_source_pin_cannot_select_another_protocol(self):
        fake = {"final_ipa": {"protocol_sha256": self.b.IDENTITY["protocol_sha256"]}}
        write_json(self.packet / "EXECUTION_PLAN.json", fake)
        with self.assertRaisesRegex(ValueError, "INDEPENDENT_REGISTRATION_HASH"):
            v7cli.run(self.packet, self.output, registration_sha256="a" * 64)
        self.assertFalse(self.output.exists())

    def test_replayed_failure_stops_before_snapshots_and_calibration_is_diagnostic(self):
        fixture = self.b.document(self.result, self.b.BLIND_RESULT)
        receipt = {"batches": {"scorer_blind": {"passed": fixture["gate"]["passed"]}},
                   "training_authorized": False, "data_admitted": False}
        with patch.object(self.b, "replay", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "REGISTERED_G1_BLIND_FAILED"):
                v7cli.run(self.packet, self.output, self.root / "snapshot", registration_sha256=self.b.REGISTRATION)
            self.assertFalse(self.output.exists())
            self.assertFalse((self.root / "snapshot").exists())
            with self.assertRaisesRegex(ValueError, "DIAGNOSTIC_HAS_NO_TRAINING_SNAPSHOTS"):
                v7cli.run(self.packet, self.output, self.root / "snapshot", registration_sha256=self.b.REGISTRATION,
                          verify_g1="calibration")
            v7cli.run(self.packet, self.output, registration_sha256=self.b.REGISTRATION, verify_g1="blind")
        self.assertEqual({p.name for p in self.output.iterdir()}, {"G1_READBACK.json"})
        self.assertEqual(json.loads((self.output / "G1_READBACK.json").read_bytes()), receipt)

    def test_missing_changed_model_lock_stops_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "NATIVE_MODEL_LOCK"):
            self.b.check_observer_locks(self.packet)
        lock = self.packet / "observations/phoneme/model-lock.json"
        write_json(lock, {"initialization_status": "ready"})
        with self.assertRaisesRegex(ValueError, "NATIVE_MODEL_LOCK_phoneme"):
            self.b.check_observer_locks(self.packet)


class SixthCustodyTests(unittest.TestCase):
    def setUp(self):
        self.s = v7cli.composite
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.packet = self.root / "packet"
        self.packet.mkdir()
        self.out = self.root / "admission"

    def test_published_sixth_raw_bytes_and_threshold_chain(self):
        raw = (ROOT / "tests/fixtures/sixth/blind-result.json").read_bytes()
        doc = self.s.hashed(raw, self.s.BLIND_RESULT)
        gate = doc["gate"]
        self.assertEqual(ipa.digest(gate), doc["gate_canonical_sha256"])
        self.assertEqual(gate["receipt_count"], 576)
        self.assertEqual(gate["thresholds_sha256"], self.s.THRESHOLDS)
        self.assertEqual(gate["passed"], doc["counts"]["passed"])
        with self.assertRaisesRegex(ValueError, "SIXTH_PUBLIC_BYTES_CHANGED"):
            self.s.hashed(raw + b" ", self.s.BLIND_RESULT)
        with self.assertRaisesRegex(ValueError, "SIXTH_INDEPENDENT_BLIND_PUBLICATION_REQUIRED"):
            self.s.blind_publication(self.root, "b" * 40, v7.sha(raw + b" "))

    def test_registration_selects_only_one_protocol(self):
        write_json(self.packet / "EXECUTION_PLAN.json", {"final_ipa": {"protocol_sha256": self.s.PROTOCOL}})
        with self.assertRaisesRegex(ValueError, "CONFLICTING_REGISTERED_G1_PROTOCOLS"):
            v7cli.run(self.packet, self.out, registration_sha256=v7cli.b58.REGISTRATION)
        with self.assertRaisesRegex(ValueError, "SIXTH_INDEPENDENT_SOURCE_REGISTRATION"):
            v7cli.run(self.packet, self.out, registration_sha256="f" * 64)
        with self.assertRaisesRegex(ValueError, "SIXTH_UNEXPECTED_B58_INPUTS"):
            v7cli.run(self.packet, self.out, registration_sha256=self.s.REGISTRATION, b58_inputs=self.root)
        self.assertFalse(self.out.exists())

    def test_summary_without_registered_raw_inputs_stops(self):
        write_json(self.packet / "GATE.json", {"passed": True})
        with self.assertRaisesRegex(ValueError, "OPERATOR_NATIVE_RUNTIME_REQUIRED"):
            v7cli.run(self.packet, self.out, producer_repo=self.root, registration_sha256=self.s.REGISTRATION)
        with self.assertRaisesRegex(ValueError, "PRIVATE_STAGE_AND_ARCHIVE_REQUIRED"):
            v7cli.run(self.packet, self.out, producer_repo=self.root, native_runtime=self.root,
                      registration_sha256=self.s.REGISTRATION)
        self.assertFalse(self.out.exists())

    def test_readback_rejects_changed_output_before_accepting_status(self):
        original = self.root / "stage/assessment"
        original.mkdir(parents=True)
        measured = self.root / "measured"
        measured.mkdir()
        for name in ("FINAL_IPA_EVIDENCE.json", "PRIVATE_CONFUSION.json", "GATE.json"):
            write_json(original / name, {})
            write_json(measured / name, {})
        write_json(original / "GATE.json", {"passed": True})
        with self.assertRaisesRegex(ValueError, "ORIGINAL_ARTIFACT_CHANGED_GATE"):
            self.s.verify_output(self.s.BLIND, original.parent, measured, {}, {}, 0)
        (measured / "FINAL_IPA_EVIDENCE.json").unlink()
        with self.assertRaisesRegex(ValueError, "INCOMPLETE_PRODUCER_OUTPUT"):
            self.s.verify_output(self.s.BLIND, original.parent, measured, {}, {}, 0)

    def test_failed_blind_and_positive_g1_without_g2_never_write_training_files(self):
        for passed, error in ((False, "SIXTH_REGISTERED_G1_BLIND_FAILED"),
                              (True, "SIXTH_DOWNSTREAM_G2_FORMAL_PACKET_REQUIRED")):
            synthetic = {"batches": {self.s.BLIND: {"passed": passed}}, "training_authorized": False}
            with self.subTest(passed=passed), patch.object(self.s, "replay", return_value=synthetic):
                with self.assertRaisesRegex(ValueError, error):
                    v7cli.run(self.packet, self.out, self.root / "snapshots", registration_sha256=self.s.REGISTRATION)
                self.assertFalse(self.out.exists())
                self.assertFalse((self.root / "snapshots").exists())

    def test_diagnostic_writes_only_readback(self):
        synthetic = {"batches": {self.s.CAL: {"passed": True}}, "training_authorized": False}
        with patch.object(self.s, "replay", return_value=synthetic):
            with self.assertRaisesRegex(ValueError, "SIXTH_DIAGNOSTIC_HAS_NO_TRAINING_SNAPSHOTS"):
                v7cli.run(self.packet, self.out, self.root / "snapshots",
                          registration_sha256=self.s.REGISTRATION, verify_g1="calibration")
            v7cli.run(self.packet, self.out, registration_sha256=self.s.REGISTRATION, verify_g1="calibration")
        self.assertEqual([p.name for p in self.out.iterdir()], ["G1_READBACK.json"])
        self.assertEqual(json.loads((self.out / "G1_READBACK.json").read_bytes()), synthetic)


class SeventhAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.packet = self.root / "packet"
        self.packet.mkdir()
        self.output = self.root / "out"
        self.args = dict(registration_sha256=v7cli.seventh.REGISTRATION)

    def test_failure_refuses_before_any_dataset_or_model_output(self):
        receipt = {"batches": {"scorer_blind": {"passed": False}}}
        with patch.object(v7cli.seventh, "replay", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "SEVENTH_REGISTERED_G1_BLIND_FAILED"):
                v7cli.run(self.packet, self.output, **self.args)
        self.assertFalse(self.output.exists())

    def test_verified_g1_alone_still_requires_a_g2_packet(self):
        receipt = {"batches": {"scorer_blind": {"passed": True}}}
        with patch.object(v7cli.seventh, "replay", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "SEVENTH_REGISTERED_G2_PACKET_REQUIRED"):
                v7cli.run(self.packet, self.output, **self.args)
        self.assertFalse(self.output.exists())

    def test_cannot_mix_sixth_plan_and_seventh_registration(self):
        plan = {"final_ipa": {"protocol_sha256": v7cli.composite.PROTOCOL}}
        (self.packet / "EXECUTION_PLAN.json").write_text(json.dumps(plan))
        with patch.object(v7cli.seventh, "replay") as replay:
            with self.assertRaisesRegex(ValueError, "CONFLICTING_REGISTERED_G1_PROTOCOLS"):
                v7cli.run(self.packet, self.output, **self.args)
            replay.assert_not_called()

    def test_public_commit_must_serve_the_frozen_bytes(self):
        module = v7cli.seventh
        raw = b'{"training_authority":false}\n'
        pin = {"path": "example.json", "sha256": module.sha(raw)}
        with patch.object(module, "git", return_value=raw):
            document, returned = module.public(self.root, "a" * 40, pin)
        self.assertIs(document["training_authority"], False)
        self.assertEqual(returned, raw)
        with patch.object(module, "git", return_value=raw + b" "):
            with self.assertRaisesRegex(ValueError, "SEVENTH_PUBLISHED_BYTES"):
                module.public(self.root, "a" * 40, pin)
        with patch.object(module, "git") as git:
            with self.assertRaisesRegex(ValueError, "SEVENTH_PUBLIC_GIT_COMMIT"):
                module.public(self.root, "main", pin)
            git.assert_not_called()

    def test_diagnostic_has_no_training_snapshots(self):
        with patch.object(v7cli.seventh, "replay") as replay:
            with self.assertRaisesRegex(ValueError, "DIAGNOSTIC_HAS_NO_TRAINING_SNAPSHOTS"):
                v7cli.run(
                    self.packet, self.output, snapshots_output=self.root / "snapshots",
                    verify_g1="blind", **self.args
                )
            replay.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
