"""R40 source/byte/child-process fixtures; never a model call or G1 result.

The observer metadata fixture is the unchanged original public contract. All
cohorts, runtime outputs and stage results below are explicit invented fixtures.
Registry patches occur only inside test contexts and authorize no real study.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
sys.path.insert(0, str(ROOT / "tests"))
import r35_entry as entry
import r35_g2 as g2
from r40_formal import common, intake_g1, prepare, run_stage, verify_g1
import test_english_kws_v7_r35_formal as old_fixture
import test_english_kws_v7_r35_entry as entry_fixture


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def runtime_fixture(root):
    binary = root / "fixture-interpreter"
    binary.write_text("fixture, not an executable model runtime\n")
    return {"schema": "kws-r40-prospective-runtime-preflight-v1", "study_id": common.STUDY_ID,
        "common_sha256": common.sha(common.HERE / "common.py"),
        "runtimes": {role: {"schema": "kws-r40-runtime-import-preflight-v1", "role": role,
            "executable": str(binary), "executable_sha256": common.sha(binary),
            "imports": list(names), "versions": dict.fromkeys(names, "explicit-fixture"),
            "model_calls": 0, "source_calls": 0} for role, names in common.RUNTIME_IMPORTS.items()},
        "source_calls": 0, "model_calls": 0, "training_authority": False}


def protocol_fixture(root):
    observer = json.loads((ROOT / "tests/fixtures/r35-original-observer-contract.json").read_bytes())
    runtime = runtime_fixture(root)
    dump(root / "RUNTIME_PREFLIGHT.json", runtime)
    return dict(observer, schema="kws-r35-prospective-g1-v1", study_id=common.STUDY_ID,
        candidate_model_sha256=entry.R35_MODEL, upstream_r35_freeze_sha256=common.FREEZE,
        readout_sha256=common.READOUT, fixed_cutoffs=common.CUTS, role_sizes=common.ROLES,
        encoder_runtime=common.ENCODER_RUNTIME,
        calibration_rule={"fit_thresholds": False, "wrong_named_acceptances_max": 0,
                          "own_support_per_engine_min": 1},
        blind_rule={"own_support_per_name_min": 10, "own_support_per_name_per_engine_min": 4,
                    "target_false_acceptances_max": 0, "target_non_target_denominator": 132},
        observation_policy={"all_four_original_returns_required": True,
            "missing_or_failed_return": "incomplete_batch_no_admission",
            "empty_asr_return": "retain_verbatim_diagnostic_keep_planned_row",
            "asr_consensus_is_truth": False, "decision_function": "unchanged_frozen_R35_acoustic_readout"},
        held_blind_engine_required=True, training_authority=False,
        worker_archive_sha256=common.WORKER_ARCHIVE, upstream_observer_protocol_sha256=common.OBSERVER_PROTOCOL,
        history_sha256=common.HISTORY_SHA256, history_count=common.HISTORY_COUNT,
        source_policy_sha256=common.SOURCE_POLICY_SHA256, request_policy_sha256=common.REQUEST_POLICY_SHA256,
        reserved_blind_design_sha256=common.RESERVED_BLIND_DESIGN_SHA256,
        design_sha256=common.DESIGN_SHA256, blind_custody_sha256=common.BLIND_CUSTODY_SHA256,
        open_program_independence_sha256=common.OPEN_PROGRAM_INDEPENDENCE_SHA256,
        execution_budget=common.EXECUTION_BUDGET, timeouts_seconds=common.TIMEOUTS,
        stage_supervision=common.STAGE_SUPERVISION,
        blind_design_access=common.BLIND_ACCESS,
        runtime_preflight=runtime, runtime_preflight_sha256=common.sha(root / "RUNTIME_PREFLIGHT.json"),
        verification_files={name: common.sha(common.HERE / name)
            for name in ("common.py", "run_stage.py", "verify_g1.py", "intake_g1.py")})


class RoundContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.p = protocol_fixture(self.root)
        self.path = self.root / "protocol.json"

    def validate(self, value=None):
        dump(self.path, self.p if value is None else value)
        return common.protocol(self.path, common.sha(self.path))

    def test_r37_frozen_bytes_and_gate_arithmetic_remain_exact(self):
        original = ROOT / "research/english_kws_v7/r35_formal"
        for name, pin in entry.ROUNDS[entry.R37_PROTOCOL]["verification_files"].items():
            self.assertEqual(common.sha(original / name), pin)
        for name in ("adjudicate", "floats", "argmax", "npy", "native_return", "observers"):
            functions = []
            for folder in (original, common.HERE):
                tree = ast.parse((folder / "verify_g1.py").read_text())
                functions.append(ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name),
                                          include_attributes=False))
            self.assertEqual(*functions, name)
        self.assertEqual(common.CUTS, old_fixture.common.CUTS)
        self.assertEqual(common.FREEZE, old_fixture.common.FREEZE)
        self.assertEqual(common.READOUT, old_fixture.common.READOUT)

    def test_new_scope_policy_history_and_full_cold_budget_are_mandatory(self):
        self.assertEqual(self.validate(), self.p)
        for field, value in (("study_id", old_fixture.common.STUDY_ID),
                ("history_sha256", old_fixture.common.HISTORY_SHA256), ("history_count", 13828),
                ("source_policy_sha256", digest("unreviewed policy")),
                ("request_policy_sha256", digest("unreviewed bridge")),
                ("execution_budget", dict(common.EXECUTION_BUDGET, r35_total_per_component=216)),
                ("timeouts_seconds", dict(common.TIMEOUTS, encoder_stage=0)),
                ("stage_supervision", dict(common.STAGE_SUPERVISION, child_processes=2))):
            changed = copy.deepcopy(self.p); changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(changed)
        self.assertEqual(sum(common.EXECUTION_BUDGET[name]["english"] for name in
            ("initial_r35", "calibration_cold", "blind_evaluation_cold", "intake_cold")), 720)

    def test_missing_changed_or_mixed_formal_executables_rejected(self):
        for filename in self.p["verification_files"]:
            for mutation in ("missing", "old"):
                changed = copy.deepcopy(self.p)
                if mutation == "missing":
                    changed["verification_files"].pop(filename)
                else:
                    changed["verification_files"][filename] = entry.ROUNDS[entry.R37_PROTOCOL]["verification_files"][filename]
                with self.subTest(filename=filename, mutation=mutation), self.assertRaisesRegex(ValueError, "FORMAL_EXECUTABLE"):
                    self.validate(changed)

    def test_actual_new_round_registry_pins_and_g2_dispatch(self):
        entries = [(pin, trust) for pin, trust in entry.ROUNDS.items() if trust["study_id"] == common.STUDY_ID]
        self.assertEqual(len(entries), 1)
        pin, trust = entries[0]
        self.assertEqual(trust["model_sha256"], entry.R35_MODEL)
        self.assertEqual(trust["verification_files"], self.p["verification_files"])
        self.assertEqual(entry.ROUND_VALIDATORS[pin], "r40_formal/common.py")
        self.assertEqual(trust["intake_cleanup_grace_seconds"], 13)
        self.assertIn("entry.registered_protocol", (ROOT / "research/english_kws_v7/r35_g2.py").read_text())

    def test_new_round_cannot_leave_shared_frozen_g2_helpers_unpinned(self):
        real_sha = g2.sha
        for name in g2.FROZEN_CORE_FILES:
            path = g2.HERE / "r35_formal" / name
            self.assertIn(path.relative_to(ROOT).as_posix(), g2.code_pins())
            with patch.object(g2, "sha", side_effect=lambda value: digest("changed core")
                              if Path(value) == path else real_sha(value)):
                with self.assertRaisesRegex(ValueError, "R35_G2_FROZEN_CORE"):
                    g2.validate_registration({})

    def test_registered_dispatch_runs_new_validator_and_rejects_old_mixed_or_unknown(self):
        self.validate()
        pin = common.sha(self.path)
        trust = {pin: {"study_id": common.STUDY_ID, "model_sha256": entry.R35_MODEL,
                       "verification_files": self.p["verification_files"]}}
        # Isolated constructed protocol; production registry remains exact.
        with patch.object(entry, "ROUNDS", trust), patch.object(entry, "ROUND_VALIDATORS", {pin: "r40_formal/common.py"}):
            self.assertEqual(entry.registered_protocol(self.path, pin), self.p)
            with self.assertRaisesRegex(ValueError, "REGISTERED_ROUND_VALIDATOR"):
                entry.registered_protocol(self.path, digest("unregistered"))
            with patch.object(entry, "ROUND_VALIDATORS", {pin: "r35_formal/common.py"}):
                with self.assertRaisesRegex(ValueError, "PINNED_ROUND_VALIDATOR"):
                    entry.registered_protocol(self.path, pin)
        changed = copy.deepcopy(self.p); changed["study_id"] = old_fixture.common.STUDY_ID
        self.validate()  # Restore original test protocol before raw-byte check.
        dump(self.path, changed)
        with patch.object(entry, "ROUNDS", trust), patch.object(entry, "ROUND_VALIDATORS", {pin: "r40_formal/common.py"}):
            with self.assertRaisesRegex(ValueError, "REGISTERED_PROTOCOL_BYTES"):
                entry.registered_protocol(self.path, pin)

    def test_constructed_ten_file_entry_public_chain_reaches_real_r40_g2_context(self):
        fixture = entry_fixture.EntryTests("test_exact_intake_is_read_without_fabricating_future_gates")
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        old = fixture.docs["PROTOCOL.json"]
        value = dict(self.p, **{name: old[name] for name in ("source_parents", "source_implementation_sha256",
            "observer_implementation_sha256", "source_plan_sha256", "candidate_model_sha256")})
        fixture.study = common.STUDY_ID
        fixture.docs["PROTOCOL.json"] = value
        protocol_pin = entry.digest(entry_fixture.encoded(value))
        for name in ("REGISTRATION.json", "CALIBRATION.json", "GATE.json"):
            fixture.docs[name]["study_id"] = common.STUDY_ID
        fixture.docs["REGISTRATION.json"].update(protocol_sha256=protocol_pin, history_file_sha256=common.HISTORY_SHA256)
        fixture.trust.clear()
        fixture.trust[protocol_pin] = dict(study_id=common.STUDY_ID,
            model_sha256=value["candidate_model_sha256"], verification_files=value["verification_files"])
        fixture.refresh()
        repo, git = fixture.publish()
        source_protocol = g2.ipa.REGISTRY_SHA256
        stage = self.root / "voxcpm_targets"
        folder = stage / "controls/blind"; folder.mkdir(parents=True)
        rows = []
        for index in range(8):
            ident = f"{index + 10000:032x}"; pcm = struct.pack("<h", index + 1) * 6400
            path = folder / (ident + ".wav")
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 16000, 6400, "NONE", "not compressed")); stream.writeframes(pcm)
            rows.append(dict(id=ident, samples=6400, wav_sha256=entry.sha(path), pcm_sha256=entry.digest(pcm)))
        manifest = folder / "manifest.json"; dump(manifest, {"rows": rows})
        journal = self.root / "native-fixture"; journal.mkdir()
        native_plan = digest("no model native fixture plan")
        dump(journal / "SEALED.json", dict(plan_sha256=native_plan, rows={r["id"]: r for r in rows}))
        with (patch.object(entry, "R35_MODEL", value["candidate_model_sha256"]),
              patch.object(entry, "ROUND_VALIDATORS", {protocol_pin: "r40_formal/common.py"})):
            g1 = entry.entry(fixture.entry)
            source = dict(g1, schema="kws-r35-final-ipa-source-registration-v1", protocol_sha256=source_protocol,
                worker_sha256=g2.ipa.R13_WORKER_SHA256, g1_entry_sha256=entry.sha(fixture.entry / "ENTRY.json"),
                training_authority=False, source_calls_at_preparation=0, g2_code_pins=g2.code_pins(),
                observer_launcher_sha256=entry.sha(g2.HERE / "r35_g2_observe.py"),
                scoring_runner_sha256=entry.sha(g2.HERE / "r35_g2_run.py"),
                preregistered={stage.name: dict(planned=8, mothers=8, native_plan_sha256=native_plan,
                                               design_sha256=digest("constructed design"))},
                native_acquisitions={stage.name: dict(seal_sha256=entry.sha(journal / "SEALED.json"))})
            path = repo / "source.json"; dump(path, source)
            git("add", "source.json"); git("commit", "-m", "explicit constructed R40 G2 source fixture")
            revision = git("rev-parse", "HEAD"); git("update-ref", "refs/remotes/origin/main", revision)
            args = SimpleNamespace(entry=fixture.entry, repo=repo, source_registration=path,
                source_registration_sha256=entry.sha(path), source_registration_ref=revision + ":source.json",
                prior_gate=[], role=stage.name, stage=stage, manifest=manifest,
                manifest_sha256=entry.sha(manifest), native_journal=journal)
            actual_source, actual_g1, actual_protocol, actual_rows = g2.execution_context(args)
        self.assertEqual((actual_source, actual_g1, actual_protocol, actual_rows), (source, g1, value, rows))
        self.assertEqual(actual_protocol["study_id"], common.STUDY_ID)
        self.assertFalse((stage / "r35").exists())

    def test_failed_calibration_and_full_blind_floors_are_unchanged(self):
        for role in common.ROLES:
            design = old_fixture.cohort(role)
            original = old_fixture.decisions(design)
            for selected in (None, *range(len(design["rows"]))):
                measured = copy.deepcopy(original)
                if selected is not None:
                    measured[design["rows"][selected]["id"]]["result"]["prediction"] = "MERO"
                self.assertEqual(verify_g1.adjudicate(design, measured, role),
                                 old_fixture.verify_g1.adjudicate(design, measured, role))
        cal = old_fixture.cohort(common.CAL)
        measured = old_fixture.decisions(cal)
        measured[cal["rows"][-1]["id"]]["result"]["prediction"] = "MIRO"
        self.assertFalse(verify_g1.adjudicate(cal, measured, common.CAL)["passed"])
        blind = old_fixture.cohort(common.BLIND)
        predictions = old_fixture.decisions(blind)
        for condition in common.NAMES:
            selected = [r for r in blind["rows"] if r["condition_id"] == condition and r["engine"] == "held"]
            for row in selected[:2]:
                predictions[row["id"]]["result"]["prediction"] = "OTHER"
        verdict = verify_g1.adjudicate(blind, predictions, common.BLIND)
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["target_non_target_denominator"], {"MERO": 132, "VOSEN": 132})
        for value in (common.CUTS["MERO"], common.CUTS["VOSEN"]):
            self.assertEqual(g2.prediction({"raw": "MERO", "margin": value, "prediction": "OTHER"}), "UNKNOWN")

    def test_runtime_receipt_bytes_scope_and_current_interpreter_join(self):
        self.validate()
        common.check_preflight_file(self.root, self.p)
        runtime = self.p["runtime_preflight"]["runtimes"]["encoder"]
        common.require_runtime(self.p, "encoder", runtime["executable"])
        with self.assertRaisesRegex(ValueError, "REGISTERED_OWNING_RUNTIME"):
            common.require_runtime(self.p, "encoder", sys.executable)
        for field, value in (("study_id", old_fixture.common.STUDY_ID), ("model_calls", 1),
                             ("source_calls", True), ("common_sha256", digest("old common"))):
            changed = copy.deepcopy(self.p); changed["runtime_preflight"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "PREFLIGHT"):
                self.validate(changed)
        Path(runtime["executable"]).write_text("changed interpreter fixture")
        with self.assertRaisesRegex(ValueError, "UNCHANGED_PREFLIGHT_INTERPRETER"):
            common.check_preflight_file(self.root, self.p)


class ImportPreflight(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def interpreter(self, name, fails=False):
        path = self.root / name
        body = ("#!" + sys.executable + "\nimport hashlib,json,pathlib,sys\n"
            "p=pathlib.Path(sys.argv[0]).absolute()\n"
            "p.with_suffix('.called').write_text('import-only transport fixture')\n"
            "i=sys.argv.index('-c');role,names=sys.argv[i+2],sys.argv[i+3:]\n")
        if fails:
            body += "raise SystemExit('deliberate missing scipy fixture')\n"
        else:
            body += ("print(json.dumps(dict(schema='kws-r40-runtime-import-preflight-v1',role=role,"
                "executable=str(p),executable_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),"
                "imports=names,versions={n:'explicit-fixture' for n in names},model_calls=0,source_calls=0)))\n")
        path.write_text(body); path.chmod(0o700)
        return path

    def test_each_dependency_is_checked_by_its_own_interpreter_before_any_model(self):
        verifier, encoder = self.interpreter("verifier"), self.interpreter("encoder")
        value = common.preflight_receipt(verifier, encoder)
        common.check_preflight(value)
        self.assertEqual(value["runtimes"]["verifier"]["imports"], ["numpy", "scipy.signal"])
        self.assertEqual(value["runtimes"]["encoder"]["imports"], ["numpy", "torch", "transformers"])
        self.assertEqual((value["model_calls"], value["source_calls"]), (0, 0))

    def test_missing_outer_scipy_stops_before_encoder_preflight_or_registration(self):
        verifier, encoder = self.interpreter("bad-verifier", True), self.interpreter("unused-encoder")
        with self.assertRaisesRegex(ValueError, "R40_VERIFIER_IMPORT_PREFLIGHT_FAILED"):
            common.preflight_receipt(verifier, encoder)
        self.assertFalse(encoder.with_suffix(".called").exists())
        self.assertFalse((self.root / "protocol.json").exists())


class BlindMetadataBoundary(unittest.TestCase):
    def setUp(self):
        self.fixture = old_fixture.RegistrationBoundary("test_complete_disjoint_whole_parent_design")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.study = self.fixture.study
        self.p = protocol_fixture(self.study)
        dump(self.study / "source/source-plan.json", {"execution_budget": common.EXECUTION_BUDGET,
             "timeouts_seconds": common.TIMEOUTS, "stage_supervision": common.STAGE_SUPERVISION})
        for name in ("policy.py", "request_policy.py"):
            (self.study / "source" / name).write_text("explicit unexecuted fixture\n")
        self.p.update(self.fixture.p, source_plan_sha256=common.sha(self.study / "source/source-plan.json"),
                      source_policy_sha256=common.sha(self.study / "source/policy.py"),
                      request_policy_sha256=common.sha(self.study / "source/request_policy.py"))
        self.reg = self.fixture.reg
        self.reg.update(study_id=common.STUDY_ID, source_plan_sha256=self.p["source_plan_sha256"])
        dump(self.study / "registration.json", self.reg)
        self.blind = self.study / common.BLIND / "design.json"

    def check(self, calibration_ref=None, gate=None):
        real_read = common.read
        seen = []
        def guarded(path):
            if Path(path) == self.blind:
                seen.append("protected rows")
                self.assertIsNotNone(calibration_ref)
                self.assertEqual(gate.call_count, 1)
            return real_read(path)
        with (patch.object(common, "protocol", return_value=self.p),
              patch.object(common, "public", return_value=common.registration_commitment(self.study, self.p)),
              patch.object(common, "check_blind_custody", return_value={"explicit_metadata_fixture": True}),
              patch.object(common, "check_open_program_independence", return_value={"explicit_metadata_fixture": True}),
              patch.object(common, "read", side_effect=guarded)):
            result = common.check_registration(self.study, self.study / "protocol.json", "e" * 64,
                self.study, "f" * 40 + ":fixture.json", calibration_ref)
        return result, seen

    def test_calibration_uses_custodian_hashes_without_parsing_blind_rows(self):
        result, seen = self.check()
        self.assertIsNone(result[1][common.BLIND])
        self.assertEqual(len(result[1][common.CAL]["rows"]), 72)
        self.assertEqual(seen, [])

    def test_failed_or_unpublished_calibration_cannot_open_protected_rows(self):
        with patch.object(common, "check_calibration_commitment", side_effect=ValueError("UNPUBLISHED_OR_FAILED_CAL")) as gate:
            with self.assertRaisesRegex(ValueError, "UNPUBLISHED_OR_FAILED_CAL"):
                self.check("1" * 40 + ":fixture.json", gate)
            self.assertEqual(gate.call_count, 1)

    def test_verified_public_calibration_precedes_full_blind_structure_validation(self):
        with patch.object(common, "check_calibration_commitment") as gate:
            result, seen = self.check("1" * 40 + ":fixture.json", gate)
        self.assertEqual(len(result[1][common.BLIND]["rows"]), 144)
        self.assertEqual(seen, ["protected rows"])
        changed = common.read(self.blind); changed["rows"].pop()
        dump(self.blind, changed)
        self.reg["preregistered"][common.BLIND]["design_sha256"] = common.sha(self.blind)
        dump(self.study / "registration.json", self.reg)
        with patch.object(common, "check_calibration_commitment") as gate:
            with self.assertRaisesRegex(ValueError, "FROZEN_COMPLETE_ROLE_DESIGN"):
                self.check("1" * 40 + ":fixture.json", gate)

    def test_unregistered_custody_receipt_is_not_a_blind_access_substitute(self):
        dump(self.study / "source/BLIND_CUSTODY.json", {"passed": True, "rows": 144})
        with self.assertRaisesRegex(ValueError, "EXACT_R40_BLIND_CUSTODY_RECEIPT"):
            common.check_blind_custody(self.study, self.reg["preregistered"])


class StageSupervisor(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.p = protocol_fixture(self.root)
        self.args = SimpleNamespace(stage="english", role=common.CAL,
            protocol=self.root / "protocol.json", candidate=self.root / "candidate",
            manifest=self.root / "manifest.json", output=self.root / "english", repo=self.root / "repo",
            protocol_sha256=digest("fixture protocol"), manifest_sha256=digest("fixture manifest"),
            registration_sha256=digest("fixture registration"), registration_ref="a" * 40 + ":fixture.json",
            supervisor_receipt=None, supervisor_sha256=None)
        self.child = self.root / "fixture_child.py"
        self.child.write_text('''import hashlib,json,pathlib,subprocess,sys,time
folder,mode=pathlib.Path(sys.argv[1]),sys.argv[2]
parent=folder.with_name(folder.name+'.supervisor')
start=parent/'STARTED.json';s=json.loads(start.read_bytes())
with (folder.parent/'child_calls').open('a') as log: log.write('one fixture child\\n')
folder.mkdir()
if mode=='timeout':
    descendant=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'])
    (folder/'descendant.pid').write_text(str(descendant.pid))
    time.sleep(20)
if mode=='failed':
    (folder/'first-return.npy').write_bytes(b'explicit non-model first-return fixture')
    (folder/'failed.json').write_text('{}')
    raise SystemExit(7)
reg={'stage':s['stage'],'role':s['role'],'protocol_sha256':s['protocol_sha256'],
     'source_registration_sha256':s['source_registration_sha256'],'manifest_sha256':s['manifest_sha256'],
     'runtime_preflight_sha256':s['runtime_preflight_sha256'],
     'supervisor_started_sha256':hashlib.sha256(start.read_bytes()).hexdigest()}
done={'stage':s['stage'],'manifest_sha256':s['manifest_sha256'],
      'attempted':s['planned_rows'],'returned':s['planned_rows'],'completed':s['planned_rows']}
(folder/'registration.json').write_text(json.dumps(reg));(folder/'completed.json').write_text(json.dumps(done))
print('explicit bounded child fixture; no model imported')
''')

    def run_parent(self, mode, timeout=None):
        def child(command, **kwargs):
            self.assertIn(str(common.HERE / "run_stage.py"), command)
            self.assertIn("--supervisor-receipt", command)
            return common.bounded_process([sys.executable, "-I", "-S", "-B", str(self.child),
                                           str(self.args.output), mode], **kwargs)
        with (patch.object(run_stage, "protocol", return_value=self.p),
              patch.object(run_stage, "check_preflight_file"), patch.object(run_stage, "require_runtime"),
              patch.object(run_stage, "bounded_process", side_effect=child) as invoked,
              patch.object(run_stage, "TIMEOUTS", dict(common.TIMEOUTS, encoder_stage=timeout or 1800))):
            try:
                return run_stage.supervise(self.args)
            finally:
                self.calls = invoked.call_count

    def test_official_parent_runs_one_child_and_binds_actual_completion_logs(self):
        self.run_parent("complete")
        self.assertEqual(self.calls, 1)
        parent = self.args.output.with_name("english.supervisor")
        self.assertEqual(common.supervised_stage(self.args.output, self.p, self.args.registration_sha256,
                                                self.args.protocol_sha256), common.sha(parent / "COMPLETED.json"))
        with self.assertRaisesRegex(ValueError, "NEW_STAGE_OUTPUT_REQUIRED"):
            self.run_parent("complete")
        self.assertEqual(self.calls, 0)
        self.assertEqual((self.root / "child_calls").read_text().count("one fixture child"), 1)
        (parent / "stdout.log").write_text("changed log")
        with self.assertRaisesRegex(ValueError, "STAGE_SUPERVISOR_LOG_BYTES"):
            common.supervised_stage(self.args.output, self.p, self.args.registration_sha256, self.args.protocol_sha256)

    def test_child_failure_preserves_return_and_never_retries(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_parent("failed")
        self.assertEqual(self.calls, 1)
        parent = self.args.output.with_name("english.supervisor")
        failed = common.read(parent / "FAILED.json")
        self.assertEqual((failed["child_exit_code"], failed["retry_attempts"]), (7, 0))
        self.assertEqual((self.args.output / "first-return.npy").read_bytes(), b"explicit non-model first-return fixture")
        self.assertFalse((parent / "COMPLETED.json").exists())

    def test_timeout_kills_child_group_and_retains_terminal_failure(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_parent("timeout", timeout=.3)
        self.assertEqual(self.calls, 1)
        parent = self.args.output.with_name("english.supervisor")
        self.assertEqual(common.read(parent / "FAILED.json")["error_type"], "TimeoutExpired")
        pid = int((self.args.output / "descendant.pid").read_text())
        stat = Path("/proc") / str(pid) / "stat"
        deadline = time.monotonic() + 1
        while stat.exists() and stat.read_text().split()[2] != "Z" and time.monotonic() < deadline:
            time.sleep(.01)  # SIGKILL delivery to the descendant is asynchronous.
        self.assertTrue(not stat.exists() or stat.read_text().split()[2] == "Z")
        self.assertFalse((parent / "COMPLETED.json").exists())
        self.assertEqual((self.root / "child_calls").read_text().count("one fixture child"), 1)

    def test_naked_child_has_no_official_parent_authority(self):
        with self.assertRaisesRegex(ValueError, "OFFICIAL_STAGE_SUPERVISOR_REQUIRED"):
            run_stage.require_supervised_child(self.args, self.p)
        self.assertFalse(self.args.output.exists())

    def test_outer_timeout_allows_nested_supervisor_to_kill_term_ignoring_child(self):
        self.assertEqual(common.TIMEOUTS["cancellation_grace"], {"stage_child": 1,
            "cold_stage_parent": 5, "intake_verifier": 9, "entry_intake": 13})
        child = self.root / "term_ignoring_child.py"
        child.write_text("import os,pathlib,signal,sys,time\n"
            "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(20)\n")
        parent = self.root / "nested_parent.py"
        parent.write_text("import importlib.util,sys\n"
            "spec=importlib.util.spec_from_file_location('nested_common',sys.argv[1]);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)\n"
            "with open(sys.argv[4],'wb') as o,open(sys.argv[5],'wb') as e:\n"
            " m.bounded_process([sys.executable,'-I','-S','-B',sys.argv[2],sys.argv[3]],stdout=o,stderr=e,timeout=20,grace=m.TIMEOUTS['cancellation_grace']['stage_child'])\n")
        pid_file = self.root / "nested.pid"
        command = [sys.executable, "-I", "-S", "-B", str(parent), str(common.HERE / "common.py"),
                   str(child), str(pid_file), str(self.root / "nested.out"), str(self.root / "nested.err")]
        pid = None
        try:
            with (self.root / "outer.out").open("wb") as out, (self.root / "outer.err").open("wb") as err:
                with self.assertRaises(subprocess.TimeoutExpired):
                    common.bounded_process(command, stdout=out, stderr=err, timeout=.4,
                                           grace=common.TIMEOUTS["cancellation_grace"]["cold_stage_parent"])
            pid = int(pid_file.read_text())
            stat = Path("/proc") / str(pid) / "stat"
            self.assertTrue(not stat.exists() or stat.read_text().split()[2] == "Z")
        finally:
            if pid is not None:
                import signal
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    unittest.main()
