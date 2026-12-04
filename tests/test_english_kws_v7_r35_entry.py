"""Synthetic custody counterexamples; no audio generation, model call or G1 result."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
import r35_entry as consumer
import english_kws_v7_r13_bridge as bridge


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def h(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def cohort(role):
    count = 6 if role == "scorer_calibration" else 12
    offset = 0 if count == 6 else 1000
    parents, rows, predictions, manifest = [], [], [], []
    for person in range(count):
        name = "fixture-person-" + str(person + offset)
        engine = "fixture-engine-a" if person < count // 2 else "fixture-engine-b"
        parents.append(dict(parent_id=name, role=role, engine=engine))
        for condition in consumer.NAMES + consumer.OPEN:
            ident = f"{offset + len(rows):032x}"
            rows.append(dict(id=ident, parent_id=name, voice_family=name, engine=engine, condition_id=condition))
            actual = condition if condition in consumer.NAMES else "OTHER"
            predictions.append(dict(id=ident, pcm_sha256=h("pcm" + ident),
                result=dict(raw=actual, margin=1., prediction=actual)))
            manifest.append(dict(id=ident, samples=16000, pcm_sha256=h("pcm" + ident), wav_sha256=h("wav" + ident)))
    design = dict(role=role, batch_id="fixture-" + role, rows=rows)
    return parents, design, {"rows": predictions}, dict(schema=1, sample_rate=16000, rows=manifest)


def result(role, study):
    count = 6 if role == "scorer_calibration" else 12
    size = count * 12
    by_engine = {name: dict.fromkeys(consumer.NAMES, count // 2)
                 for name in ("fixture-engine-a", "fixture-engine-b")}
    return dict(schema="kws-r35-prospective-g1-result-v1", study_id=study, role=role, passed=True,
        planned_rows=size, receipt_count=4 * size, threshold_fit_performed=False, training_authority=False,
        decisions={**dict.fromkeys(consumer.NAMES, count), "OTHER": count * 4},
        counts=dict(own_supported=dict.fromkeys(consumer.NAMES, count), by_engine=by_engine,
            target_false_accepts={"MERO": 0, "VOSEN": 0}, wrong_named_acceptances=0,
            engine_support={name: count * 4 for name in by_engine}),
        target_non_target_denominator={"MERO": size - count, "VOSEN": size - count},
        observer_counts={name: dict(attempted=size, returned=size, empty=0, nonempty=size) for name in consumer.PROVIDERS},
        observer_seals={name: dict(sealed_sha256=h(name + role), completion_sha256=h("done" + name + role))
                        for name in consumer.PROVIDERS},
        decision_basis="fixed_R35_acoustic_readout_not_ASR_consensus")


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.entry = self.root / "entry"
        self.entry.mkdir()
        self.study = "fixture-only-prospective-study"
        cal_parents, self.cal_design, _, _ = cohort("scorer_calibration")
        parents, design, anonymous, manifest = cohort("scorer_blind")
        model = dict(schema="synthetic-model-byte-fixture", weights_exist=False)
        verification = dict.fromkeys(("common.py", "run_stage.py", "verify_g1.py", "intake_g1.py"), h("fixture-code"))
        p = dict(schema="kws-r35-prospective-g1-v1", study_id=self.study, candidate_model_sha256=consumer.digest(encoded(model)),
            verification_files=verification, upstream_r35_freeze_sha256=consumer.FREEZE,
            readout_sha256=consumer.READOUT, fixed_cutoffs=consumer.CUTS, training_authority=False,
            source_parents=cal_parents + parents, source_implementation_sha256=h("source"),
            observer_implementation_sha256=h("observer"), source_plan_sha256=h("source-plan"), history_sha256=h("history"))
        p_pin = consumer.digest(encoded(p))
        self.trust = {p_pin: dict(study_id=self.study, model_sha256=p["candidate_model_sha256"], verification_files=verification)}
        self.patch = patch.object(consumer, "ROUNDS", self.trust)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        reg = dict(schema="kws-r35-formal-registration-v1", study_id=self.study, protocol_sha256=p_pin,
            candidate_model_sha256=p["candidate_model_sha256"], source_parents=p["source_parents"],
            source_implementation_sha256=p["source_implementation_sha256"],
            observer_implementation_sha256=p["observer_implementation_sha256"], source_plan_sha256=p["source_plan_sha256"],
            history_file_sha256=p["history_sha256"], training_authority=False,
            preregistered={role: dict(planned=len(d["rows"]), batch_id=d["batch_id"], design_sha256=consumer.digest(encoded(d)))
                           for role, d in (("scorer_calibration", self.cal_design), ("scorer_blind", design))})
        self.docs = {"MODEL.json": model, "PROTOCOL.json": p, "REGISTRATION.json": reg,
                     "DESIGN.json": design, "ANONYMOUS.json": anonymous, "MANIFEST.json": manifest,
                     "CALIBRATION.json": result("scorer_calibration", self.study),
                     "GATE.json": result("scorer_blind", self.study)}
        self.refs = [str(i) * 40 + ":fixture.json" for i in (1, 2, 3)]
        self.refresh()

    def interpreter_fixture(self, name, fail=False):
        """CLI transport stub; returned versions are explicitly fixture values."""
        executable = self.root / name
        executable.write_text("#!" + sys.executable + "\n" +
            "import hashlib, json, pathlib, subprocess, sys\n"
            "path = pathlib.Path(sys.argv[0]).absolute()\n"
            "with path.with_suffix('.argv').open('a') as log: log.write(json.dumps(sys.argv[1:])+'\\n')\n"
            "if '-c' in sys.argv:\n"
            "    index = sys.argv.index('-c')\n"
            "    role, names = sys.argv[index+2], sys.argv[index+3:]\n" +
            ("    print('ModuleNotFoundError: scipy (deliberate runtime fixture)', file=sys.stderr)\n"
             "    sys.exit(1)\n" if fail else "") +
            "    print(json.dumps(dict(schema='kws-r35-runtime-import-preflight-v1',role=role,executable=str(path),\n"
            "       executable_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),imports=names,\n"
            "       versions={n:'synthetic-cli-fixture' for n in names},model_calls=0)))\n"
            "else:\n"
            "    raise SystemExit(subprocess.run([sys.executable, *sys.argv[1:]]).returncode)\n")
        executable.chmod(0o700)
        return executable

    def refresh(self):
        def pin(name):
            return consumer.digest(encoded(self.docs[name]))
        reg, p = self.docs["REGISTRATION.json"], self.docs["PROTOCOL.json"]
        reg["preregistered"]["scorer_blind"]["design_sha256"] = pin("DESIGN.json")
        for name, role in (("CALIBRATION.json", "scorer_calibration"), ("GATE.json", "scorer_blind")):
            self.docs[name].update(batch_id=reg["preregistered"][role]["batch_id"],
                design_sha256=reg["preregistered"][role]["design_sha256"], source_registration_sha256=pin("REGISTRATION.json"),
                protocol_sha256=pin("PROTOCOL.json"), scorer_sha256=pin("MODEL.json"), upstream_r35_freeze_sha256=consumer.FREEZE)
        self.docs["THRESHOLDS.json"] = dict(schema="kws-r35-fixed-calibration-v1", study_id=self.study,
            thresholds=copy.deepcopy(consumer.CUTS), threshold_fit_performed=False, training_authority=False,
            scorer=pin("MODEL.json"), protocol_sha256=pin("PROTOCOL.json"), upstream_r35_freeze_sha256=consumer.FREEZE,
            source_registration_sha256=pin("REGISTRATION.json"), calibration_file_sha256=pin("CALIBRATION.json"))
        gate = self.docs["GATE.json"]
        gate.update(source_manifest_sha256=pin("MANIFEST.json"), thresholds_sha256=pin("THRESHOLDS.json"),
                    r35_evidence={"score": pin("ANONYMOUS.json")})
        self.docs["ADMISSION.json"] = dict(schema="kws-r35-g1-admission-v1", study_id=self.study, role="scorer_blind",
            next_roles=["voxcpm_targets", "voxcpm_nears"], protocol_sha256=pin("PROTOCOL.json"), scorer_sha256=pin("MODEL.json"),
            gate_sha256=pin("GATE.json"), thresholds_sha256=pin("THRESHOLDS.json"), source_manifest_sha256=pin("MANIFEST.json"),
            counts=copy.deepcopy(gate["counts"]), planned_rows=144, receipt_count=576, training_authority=False,
            **dict(zip(("registration_ref", "calibration_ref", "blind_result_ref"), self.refs)))
        value = dict(schema="kws-r35-final-ipa-entry-v1", study_id=self.study,
            intake_sha256=p["verification_files"]["intake_g1.py"], files={name: pin(name) for name in consumer.FILES},
            training_authority=False)
        for name, doc in self.docs.items():
            (self.entry / name).write_bytes(encoded(doc))
        (self.entry / "ENTRY.json").write_bytes(encoded(value))
        return value

    def test_exact_intake_is_read_without_fabricating_future_gates(self):
        value = consumer.entry(self.entry, consumer.sha(self.entry / "ENTRY.json"))
        self.assertEqual(value, bridge.entry(self.entry))
        self.assertEqual(set(value["g1_files"]), set(consumer.FILES))
        self.assertNotIn("gates", value)
        self.assertNotIn("formal_evidence_sha256", value)
        # Reading the entry does not register the different G2 scoring API.
        with self.assertRaisesRegex(ValueError, "REGISTERED_SCORING_ROUND"):
            bridge.ipa.scoring_generation(value)

    def test_pass_flag_cannot_replace_recomputed_predictions(self):
        row = self.docs["ANONYMOUS.json"]["rows"][0]
        row["result"].update(raw="OTHER", prediction="OTHER")
        self.refresh()  # Update all hashes, including the original score seal.
        with self.assertRaisesRegex(ValueError, "RECOMPUTED_BLIND_VERDICT"):
            consumer.entry(self.entry)

    def test_strict_cut_recomputed_before_accepting_saved_prediction(self):
        self.docs["ANONYMOUS.json"]["rows"][0]["result"]["margin"] = consumer.CUTS["MERO"]
        self.refresh()
        with self.assertRaisesRegex(ValueError, "FIXED_CUT_READBACK"):
            consumer.entry(self.entry)

    def test_failed_calibration_or_blind_cannot_be_admitted(self):
        for name in ("CALIBRATION.json", "GATE.json"):
            self.docs[name]["passed"] = False
            self.refresh()
            with self.assertRaisesRegex(ValueError, "ORIGINAL_PASS_REQUIRED"):
                consumer.entry(self.entry)
            self.docs[name]["passed"] = True
        self.docs["CALIBRATION.json"]["counts"]["wrong_named_acceptances"] = 1
        self.refresh()
        with self.assertRaisesRegex(ValueError, "ZERO_WRONG_NAMED_CALIBRATION"):
            consumer.entry(self.entry)

    def test_claimed_pass_rejects_false_accept_and_boolean_counts(self):
        gate = self.docs["GATE.json"]
        for field, value in (("MERO", 1), ("MERO", False)):
            gate["counts"]["target_false_accepts"][field] = value
            self.refresh()
            with self.assertRaisesRegex(ValueError, "ORIGINAL_COUNT_ROSTER"):
                consumer.entry(self.entry)
        gate["counts"]["target_false_accepts"]["MERO"] = 0
        gate["planned_rows"] = True
        self.refresh()
        with self.assertRaisesRegex(ValueError, "ORIGINAL_PASS_REQUIRED"):
            consumer.entry(self.entry)

    def test_empty_original_asr_is_retained_but_missing_return_fails(self):
        counts = self.docs["GATE.json"]["observer_counts"]["qwen"]
        counts.update(nonempty=0, empty=144)
        self.refresh()
        consumer.entry(self.entry)
        counts["returned"] = 143
        self.refresh()
        with self.assertRaisesRegex(ValueError, "COMPLETE_OBSERVER_DENOMINATOR"):
            consumer.entry(self.entry)

    def test_rehashed_missing_or_reused_pcm_cannot_shrink_planned_universe(self):
        manifest = self.docs["MANIFEST.json"]["rows"]
        manifest[1]["pcm_sha256"] = manifest[0]["pcm_sha256"]
        self.refresh()
        with self.assertRaisesRegex(ValueError, "BLIND_PCM_UNIVERSE"):
            consumer.entry(self.entry)
        manifest.pop()
        self.refresh()
        with self.assertRaisesRegex(ValueError, "BLIND_AUDIO_ROSTER"):
            consumer.entry(self.entry)

    def test_rehashed_design_cannot_relabel_the_sealed_predictions(self):
        self.docs["DESIGN.json"]["rows"][0]["condition_id"] = "MIRO"
        self.refresh()
        with self.assertRaisesRegex(ValueError, "WHOLE_PARENT_FACTORIAL"):
            consumer.entry(self.entry)

    def test_exact_raw_pin_roster_symlink_and_duplicate_keys(self):
        with self.assertRaisesRegex(ValueError, "ENTRY_RAW_PIN"):
            consumer.entry(self.entry, "f" * 64)
        extra = self.entry / "unexpected.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "ENTRY_ROSTER"):
            consumer.entry(self.entry)
        extra.unlink()
        path = self.entry / "GATE.json"
        saved = path.read_bytes()
        path.unlink()
        outside = self.root / "gate.json"
        outside.write_bytes(saved)
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "REGULAR_FILE"):
            consumer.entry(self.entry)
        with self.assertRaisesRegex(ValueError, "DUPLICATE_JSON_KEY"):
            consumer.decode(b'{"passed":false,"passed":true}')

    def test_unknown_protocol_and_cross_round_intake_are_rejected(self):
        value = consumer.read(self.entry / "ENTRY.json")
        value["intake_sha256"] = h("different-intake")
        (self.entry / "ENTRY.json").write_bytes(encoded(value))
        with self.assertRaisesRegex(ValueError, "EXACT_INTAKE_ENTRY"):
            consumer.entry(self.entry)
        self.refresh()
        with patch.object(consumer, "ROUNDS", {}):
            with self.assertRaisesRegex(ValueError, "UNREGISTERED_PROTOCOL"):
                consumer.entry(self.entry)

    def publish(self):
        """A real local Git history models the API-independent commitment checks."""
        repo = self.root / "data-repo"
        repo.mkdir()
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
        git("init", "-b", "main")
        git("config", "user.name", "Synthetic fixture")
        git("config", "user.email", "fixture@example.invalid")
        git("remote", "add", "origin", "https://github.com/jiying2007/kws-data.git")
        def commit(value):
            (repo / "fixture.json").write_bytes(encoded(value))
            git("add", "fixture.json")
            git("commit", "-m", "synthetic commitment fixture")
            return git("rev-parse", "HEAD") + ":fixture.json"
        pin = lambda name: consumer.sha(self.entry / name)
        reg = self.docs["REGISTRATION.json"]
        self.refs[0] = commit(dict(schema="kws-r35-formal-registration-commitment-v1", study_id=self.study,
            registration_sha256=pin("REGISTRATION.json"), protocol_sha256=pin("PROTOCOL.json"),
            candidate_model_sha256=pin("MODEL.json"), history_sha256=reg["history_file_sha256"],
            design_sha256={role: reg["preregistered"][role]["design_sha256"] for role in reg["preregistered"]},
            training_authority=False))
        self.refs[1] = commit(dict(schema="kws-r35-fixed-calibration-commitment-v1", study_id=self.study,
            registration_ref=self.refs[0], registration_sha256=pin("REGISTRATION.json"),
            threshold_lock_file_sha256=pin("THRESHOLDS.json"), calibration_file_sha256=pin("CALIBRATION.json"),
            calibration=self.docs["CALIBRATION.json"], training_authority=False))
        self.refs[2] = commit(dict(schema="kws-r35-blind-result-commitment-v1", study_id=self.study,
            registration_ref=self.refs[0], calibration_ref=self.refs[1], gate_file_sha256=pin("GATE.json"),
            gate=self.docs["GATE.json"], training_authority=False))
        git("update-ref", "refs/remotes/origin/main", self.refs[2].split(":")[0])
        self.refresh()
        return repo, git

    def test_three_actual_ordered_public_commitments_and_unpublished_tamper(self):
        repo, _ = self.publish()
        consumer.verify_public(self.entry, repo)
        self.docs["GATE.json"]["observer_counts"]["whisper"].update(empty=1, nonempty=143)
        self.refresh()
        consumer.entry(self.entry)  # A self-consistent local file is insufficient.
        with self.assertRaisesRegex(ValueError, "PUBLIC_COMMITMENT_BYTES"):
            consumer.verify_public(self.entry, repo)

    def test_same_reversed_or_unrelated_commit_history_is_rejected(self):
        repo, git = self.publish()
        original = list(self.refs)
        self.refs[1] = self.refs[0]
        self.refresh()
        with self.assertRaisesRegex(ValueError, "DISTINCT_PUBLIC_COMMITMENTS"):
            consumer.verify_public(self.entry, repo)
        self.refs[:] = list(reversed(original))
        self.refresh()
        with self.assertRaises(subprocess.CalledProcessError):
            consumer.verify_public(self.entry, repo)
        self.refs[:] = original
        self.refresh()
        git("remote", "set-url", "origin", "https://github.com/fixture/another-repo.git")
        with self.assertRaisesRegex(ValueError, "PUBLIC_DATA_ORIGIN"):
            consumer.verify_public(self.entry, repo)

    def test_failed_cold_child_keeps_original_attempt_and_cannot_restart(self):
        """A real child fails after retaining bytes; no model imports occur."""
        formal = self.root / "formal"
        formal.mkdir()
        shutil.copyfile(ROOT / "research/english_kws_v7/r35_formal/common.py", formal / "common.py")
        (formal / "run_stage.py").write_text("# no model execution in this fixture\n")
        (formal / "verify_g1.py").write_text("# no model execution in this fixture\n")
        (formal / "intake_g1.py").write_text(
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
            "attempt = out.with_name(out.name + '.started')\n"
            "attempt.mkdir()\n"
            "(attempt / 'first-return.bin').write_bytes(b'original failed fixture return')\n"
            "raise RuntimeError('deliberate retained fixture failure')\n")
        p = copy.deepcopy(self.docs["PROTOCOL.json"])
        p["verification_files"] = {name: consumer.sha(formal / name) for name in p["verification_files"]}
        protocol = self.root / "protocol.json"
        protocol.write_bytes(encoded(p))
        protocol_sha = consumer.sha(protocol)
        self.trust[protocol_sha] = dict(study_id=self.study, model_sha256=p["candidate_model_sha256"],
                                       verification_files=p["verification_files"])
        study = self.root / "study"
        study.mkdir()
        registration = copy.deepcopy(self.docs["REGISTRATION.json"])
        registration["protocol_sha256"] = protocol_sha
        (study / "registration.json").write_bytes(encoded(registration))
        original_gate = study / "scorer_blind/assessment/GATE.json"
        original_gate.parent.mkdir(parents=True)
        original_gate.write_bytes(encoded(self.docs["GATE.json"]))
        verifier_python = self.interpreter_fixture("verifier-python")
        encoder_python = self.interpreter_fixture("encoder-python")
        config = {key: str(self.root / "unused") for key in ("repo", "weights", "english_weights")}
        config.update(schema="kws-r35-intake-config-v1", protocol=str(protocol), protocol_sha256=protocol_sha,
            candidate=str(self.entry), intake=str(formal / "intake_g1.py"), study=str(study),
            verifier_python=str(verifier_python), encoder_python=str(encoder_python),
            registration_ref=self.refs[0], calibration_ref=self.refs[1], blind_result_ref=self.refs[2])
        config_path = self.root / "config.json"
        config_path.write_bytes(encoded(config))
        output = self.root / "admitted"
        broken = self.interpreter_fixture("preflight-failing-verifier", fail=True)
        broken_config = {**config, "verifier_python": str(broken)}
        config_path.write_bytes(encoded(broken_config))
        with self.assertRaisesRegex(ValueError, "VERIFIER_RUNTIME_PREFLIGHT_FAILED"):
            consumer.admit(config_path, output)
        guard, _ = consumer.research_attempt(config, p)
        self.assertFalse(guard.exists())
        self.assertFalse(output.with_name(output.name + ".consumer-started").exists())
        config_path.write_bytes(encoded(config))
        with self.assertRaises(subprocess.CalledProcessError):
            consumer.admit(config_path, output)
        attempt = self.root / "admitted.consumer-started"
        original = attempt / "entry.started/first-return.bin"
        self.assertEqual(original.read_bytes(), b"original failed fixture return")
        self.assertTrue((attempt / "STOP.json").is_file())
        self.assertFalse(output.exists())
        outer_calls = [json.loads(line) for line in verifier_python.with_suffix('.argv').read_text().splitlines()]
        inner_calls = [json.loads(line) for line in encoder_python.with_suffix('.argv').read_text().splitlines()]
        self.assertEqual(len(outer_calls), 2)
        self.assertEqual(len(inner_calls), 1)
        self.assertIn(str(formal / "intake_g1.py"), outer_calls[1])
        self.assertEqual(outer_calls[1][outer_calls[1].index("--encoder-python") + 1], str(encoder_python))
        self.assertEqual(outer_calls[0][-3:], ["verifier", "numpy", "scipy.signal"])
        self.assertEqual(inner_calls[0][-4:], ["encoder", "numpy", "torch", "transformers"])
        self.assertTrue((guard / "STOP.json").is_file())
        self.assertEqual(len(list(guard.parent.iterdir())), 1)
        with self.assertRaisesRegex(ValueError, "NO_PRIOR_CONSUMER_ATTEMPT"):
            consumer.admit(config_path, output)
        self.assertEqual(original.read_bytes(), b"original failed fixture return")
        new_output = self.root / "different-output-after-failure"
        with self.assertRaisesRegex(ValueError, "RESEARCH_INTAKE_ALREADY_CONSUMED"):
            consumer.admit(config_path, new_output)
        config["blind_result_ref"] = "9" * 40 + ":same-gate-republished.json"
        config_path.write_bytes(encoded(config))
        with self.assertRaisesRegex(ValueError, "RESEARCH_INTAKE_ALREADY_CONSUMED"):
            consumer.admit(config_path, new_output)
        after_calls = [json.loads(line) for line in verifier_python.with_suffix('.argv').read_text().splitlines()]
        self.assertEqual(after_calls, outer_calls)
        self.assertEqual(sum(str(formal / "intake_g1.py") in argv for argv in after_calls), 1)
        self.assertFalse(new_output.with_name(new_output.name + ".consumer-started").exists())
        blocked = self.root / "terminal-attempt"
        (study / "EXECUTION_STOP.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "TERMINAL_STUDY"):
            consumer.admit(config_path, blocked)
        self.assertFalse(blocked.with_name(blocked.name + ".consumer-started").exists())
        (study / "EXECUTION_STOP.json").unlink()
        for suffix in ("", ".consumer-started"):
            selected = self.root / ("dangling-output" if not suffix else "dangling-attempt")
            Path(str(selected) + suffix).symlink_to(self.root / "never-created")
            with self.assertRaisesRegex(ValueError, "NO_PRIOR_CONSUMER_ATTEMPT"):
                consumer.admit(config_path, selected)

    def test_runtime_cli_uses_two_owning_interpreters_and_explains_missing_scipy(self):
        verifier = self.interpreter_fixture("source-runtime")
        encoder = self.interpreter_fixture("phoneme-runtime")
        command = [sys.executable, "-I", "-S", "-B", str(Path(consumer.__file__)), "preflight",
                   "--verifier-python", str(verifier), "--encoder-python", str(encoder)]
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        value = json.loads(result.stdout)
        self.assertEqual(value["verifier"]["imports"], ["numpy", "scipy.signal"])
        self.assertEqual(value["encoder"]["imports"], ["numpy", "torch", "transformers"])
        self.assertEqual(value["verifier"]["executable"], str(verifier))
        self.assertEqual(value["encoder"]["executable"], str(encoder))
        broken = self.interpreter_fixture("wrong-source-runtime", fail=True)
        command[command.index("--verifier-python") + 1] = str(broken)
        calls_before = encoder.with_suffix('.argv').read_bytes()
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"R35_VERIFIER_RUNTIME_PREFLIGHT_FAILED", result.stderr)
        self.assertIn(b"no cold intake or model call started", result.stderr)
        self.assertIn(str(broken).encode(), result.stderr)
        self.assertEqual(encoder.with_suffix('.argv').read_bytes(), calls_before)

    def test_original_completion_and_public_entry_reach_bridge_without_second_intake(self):
        """Stub the neural producer only; real CLI, hashes and Git checks run."""
        formal = self.root / "formal-success"
        formal.mkdir()
        shutil.copyfile(ROOT / "research/english_kws_v7/r35_formal/common.py", formal / "common.py")
        for name in ("run_stage.py", "verify_g1.py"):
            (formal / name).write_text("# synthetic no-model producer fixture\n")
        (formal / "intake_g1.py").write_text(
            "import hashlib, json, pathlib, shutil, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
            "shutil.copytree(pathlib.Path(" + repr(str(self.entry)) + "), out)\n"
            "attempt = out.with_name(out.name + '.started')\n"
            "attempt.mkdir()\n"
            "(attempt / 'first-return.bin').write_bytes(b'synthetic original return retained')\n"
            "(attempt / 'COMPLETED.json').write_text(json.dumps(dict(\n"
            "  entry_sha256=hashlib.sha256((out / 'ENTRY.json').read_bytes()).hexdigest(),\n"
            "  training_authority=False,automatic_retry=False)))\n")
        p = self.docs["PROTOCOL.json"]
        p["verification_files"] = {name: consumer.sha(formal / name) for name in p["verification_files"]}
        protocol_sha = consumer.digest(encoded(p))
        self.trust[protocol_sha] = dict(study_id=self.study, model_sha256=p["candidate_model_sha256"],
                                       verification_files=p["verification_files"])
        self.docs["REGISTRATION.json"]["protocol_sha256"] = protocol_sha
        self.refresh()
        repo, _ = self.publish()
        study = self.root / "successful-study-fixture"
        study.mkdir()
        (study / "registration.json").write_bytes(encoded(self.docs["REGISTRATION.json"]))
        original_gate = study / "scorer_blind/assessment/GATE.json"
        original_gate.parent.mkdir(parents=True)
        original_gate.write_bytes(encoded(self.docs["GATE.json"]))
        verifier = self.interpreter_fixture("successful-outer-python")
        encoder = self.interpreter_fixture("successful-encoder-python")
        config = dict(schema="kws-r35-intake-config-v1", protocol=str(self.entry / "PROTOCOL.json"),
            protocol_sha256=protocol_sha, candidate=str(self.entry), intake=str(formal / "intake_g1.py"),
            study=str(study), repo=str(repo), verifier_python=str(verifier), encoder_python=str(encoder),
            weights=str(self.root / "unused"), english_weights=str(self.root / "unused"),
            registration_ref=self.refs[0], calibration_ref=self.refs[1], blind_result_ref=self.refs[2])
        config_path = self.root / "success-config.json"
        config_path.write_bytes(encoded(config))
        output = self.root / "verified-output"
        self.assertEqual(bridge.admit(SimpleNamespace(config=config_path, output=output)), 0)
        self.assertEqual(consumer.entry(output), consumer.entry(self.entry))
        attempt = output.with_name(output.name + ".consumer-started")
        self.assertFalse((attempt / "entry").exists())
        self.assertEqual(consumer.read(attempt / "COMPLETED.json")["entry_sha256"], consumer.sha(output / "ENTRY.json"))
        self.assertTrue((attempt / "entry.started/first-return.bin").is_file())
        guard, _ = consumer.research_attempt(config, p)
        self.assertEqual(consumer.read(guard / "COMPLETED.json")["entry_sha256"], consumer.sha(output / "ENTRY.json"))
        before = verifier.with_suffix('.argv').read_bytes()
        with self.assertRaisesRegex(ValueError, "NO_PRIOR_CONSUMER_ATTEMPT"):
            bridge.admit(SimpleNamespace(config=config_path, output=output))
        self.assertEqual(verifier.with_suffix('.argv').read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
