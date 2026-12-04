"""Portable acquisition contracts: link-time stubs, invented clocks and PCM only.

No model runtime is linked into the executable fixture; packaging is compiled
separately and its consumer only takes a function address. No board is used.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "research/english_kws_v7"
sys.path.insert(0, str(V7))
sys.path.insert(0, str(ROOT / "tests"))
import assemble_device_capture as capture
import capture_process_owner as owner
import test_english_kws_v7_device_callbacks as existing


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PortableCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = TemporaryDirectory(prefix="v7-capture-stub-")
        cls.root = Path(cls.work.name)
        cls.source = cls.root / "originals"
        cls.source.mkdir()
        cls.binary = cls.root / "capture-stub"
        cls.owner_counter = 0
        cls.owner_locations = {}
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise RuntimeError("C11 compiler is required for the portable capture contract")
        subprocess.run([compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Dclock_gettime=fixture_clock_gettime", "-I", str(V7),
            str(V7 / "tests/capture_stub.c"), str(V7 / "v7_capture.c"),
            str(V7 / "examples/v7_capture_posix.c"), str(ROOT / "tools/sha256.c"),
            "-Wl,--wrap=fsync,--wrap=fclose",
            "-o", str(cls.binary)], check=True, capture_output=True, text=True)
        cls.plan, old, traces = existing.fixture(cls.source)
        # The new portable producer declares its exact instrumented block
        # scope; the original G0 numerical limits stay unchanged.
        budget_path = cls.source / "budget.json"
        budget = json.loads(budget_path.read_text())
        budget["block_measurement_scope"] = capture.BLOCK_SCOPE
        budget_path.write_text(json.dumps(budget, sort_keys=True) + "\n")
        old["resource_budget"]["sha256"] = digest(budget_path)
        cls.plan["resource_budget_sha256"] = digest(budget_path)
        cls.plan_path = cls.source / "plan.json"
        cls.plan_path.write_text(json.dumps(cls.plan, sort_keys=True) + "\n")
        cls.plan_sha = digest(cls.plan_path)
        cls.index = dict(schema="ssc305-v7-portable-capture-index-v2", plan_sha256=cls.plan_sha,
                         origin="synthetic-test-fixture", runs={}, resource_budget=old["resource_budget"])
        for word in capture.device.WORDS:
            rows = []
            binding = old["runs"][word]["binding"]
            for i, trial in enumerate(traces[word]):
                path = cls.source / (word + "-" + trial["case_id"])
                path.mkdir()
                result = cls.run_stub("happy", path, word, word + "-room",
                    trial["case_id"], int(cls.plan["cases"][i]["word"] == word), i + 1)
                if result["status"] != 0 or result["model_calls"] != 0:
                    raise RuntimeError("pure fixture acquisition failed")
                rows.append({**{k: trial[k] for k in
                    ("case_id", "observed", "mother_sha256", "dual_mic", "afe_output")},
                    **cls.refs(path)})
            resource = cls.source / (word + "-resource")
            resource.mkdir()
            session = old["runs"][word]["resources"]["session_id"]
            result = cls.run_stub("resource", resource, word, session, "unused", 0, 1)
            if result["status"] != 0:
                raise RuntimeError("resource fixture acquisition failed")
            cls.index["runs"][word] = dict(binding=binding, trials=rows,
                resources=dict(**cls.refs(resource), session_id=session,
                    runtime_soak=old["runs"][word]["resources"]["runtime_soak"]))

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    @classmethod
    def run_stub(cls, scenario, path, word="MERO", session="test-session",
                 case="fixture-test", event=1, seed=1):
        command = [str(cls.binary), scenario, str(path),
            str(cls.source / (word + ".bin")), session, case, str(event), str(seed)]
        cls.owner_counter += 1
        location = path.with_name(path.name + "-owner-" + str(cls.owner_counter))
        observed = owner.observe(command, path, location, 30)
        cls.owner_locations.setdefault(str(path), location)
        stdout, stderr = (location / "stdout.bin").read_bytes(), (location / "stderr.bin").read_bytes()
        if not stdout:
            raise subprocess.CalledProcessError(observed["process_exit_code"], command, stdout, stderr)
        result = json.loads(stdout)
        result["status"] = result["capture_status"]
        result.update(json.loads(stderr))
        result["process_exit_code"] = observed["process_exit_code"]
        return result

    @classmethod
    def ref(cls, path):
        return dict(path=str(path.relative_to(cls.source)), sha256=digest(path))

    @classmethod
    def refs(cls, path):
        refs = {key: cls.ref(path / filename) for key, filename in
                (("journal", "journal.jsonl"), ("pcm", "input.s16le"), ("outcome", "outcome.json"))}
        location = cls.owner_locations[str(path)]
        refs.update({key: cls.ref(location / filename) for key, filename in
                     (("owner", "owner.json"), ("stdout", "stdout.bin"), ("stderr", "stderr.bin"))})
        return refs

    def setUp(self):
        self.temp = TemporaryDirectory(prefix="v7-capture-case-")
        self.addCleanup(self.temp.cleanup)
        self.temp_path = Path(self.temp.name)
        self.index_doc = copy.deepcopy(self.index)
        self.output = self.temp_path / "bundle"

    def run_assembly(self, document=None):
        path = self.temp_path / "index.json"
        path.write_text(json.dumps(document if document is not None else self.index_doc) + "\n")
        return capture.assemble(self.plan_path, self.plan_sha, path, digest(path), self.source, self.output)

    def mutate_file(self, name, raw):
        folder = self.source / self.temp_path.name
        folder.mkdir(exist_ok=True)
        path = folder / name
        path.write_bytes(raw)
        return self.ref(path)

    def rebind_fixture_owner(self, spec, *, stdout=None):
        # Isolated synthetic counterexamples only: reach the later AFE/window
        # guards without an unrelated stale test-fixture hash masking them.
        if stdout is None:
            terminal = json.loads((self.source / spec["stdout"]["path"]).read_bytes())
            for key in ("journal", "pcm", "outcome"):
                terminal[key + "_sha256"] = spec[key]["sha256"]
            stdout = json.dumps(terminal).encode() + b"\n"
        spec["stdout"] = self.mutate_file("rebound-terminal.bin", stdout)
        document = json.loads((self.source / spec["owner"]["path"]).read_bytes())
        for key in ("journal", "pcm", "outcome", "stdout", "stderr"):
            document["files"][key] = dict(sha256=spec[key]["sha256"],
                bytes=(self.source / spec[key]["path"]).stat().st_size)
        spec["owner"] = self.mutate_file("rebound-owner.json", json.dumps(document).encode())

    def test_full_native_stub_to_existing_reader_preserves_denominator_and_scope(self):
        result = self.run_assembly()
        measured = capture.device.score(self.plan_path, self.plan_sha, self.output, result["evidence_sha256"])
        self.assertEqual(result["candidate_replays"], 384)
        self.assertEqual(measured["planned_physical_attempts"], 192)
        self.assertEqual(measured["origin"], "synthetic-test-fixture")
        self.assertFalse(result["physical_origin_verified"])
        self.assertFalse(result["shipping_approved"])
        self.assertFalse(measured["shipping_approved"])
        self.assertEqual(measured["candidates_meeting_numeric_gates"], ["MERO", "VOSEN"])
        for word in capture.device.WORDS:
            for distance in (3, 5):
                cell = measured["candidates"][word]["distance_m"][str(distance)]
                self.assertEqual((cell["planned"], cell["matched"], cell["p95_ms"]), (32, 32, 50))
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(result["hardware_calls"], 0)

    def test_cli_and_missing_resources_cannot_manufacture_qualification(self):
        for run in self.index_doc["runs"].values():
            del run["resources"]
        path = self.temp_path / "index.json"
        path.write_text(json.dumps(self.index_doc) + "\n")
        flags = ["-OO"] if sys.flags.optimize == 2 else []
        run = subprocess.run([sys.executable, "-I", "-S", "-B", *flags,
            str(V7 / "assemble_device_capture.py"), "--plan", str(self.plan_path),
            "--plan-sha256", self.plan_sha, "--index", str(path), "--index-sha256", digest(path),
            "--root", str(self.source), "--output", str(self.output)],
            check=True, capture_output=True, text=True)
        result = json.loads(run.stdout)
        measured = capture.device.score(self.plan_path, self.plan_sha, self.output, result["evidence_sha256"])
        self.assertEqual(measured["candidates_meeting_numeric_gates"], [])
        self.assertFalse(measured["shipping_approved"])
        self.assertTrue(all(x["resource_status"] == "missing_device_resource_trace"
                            for x in measured["candidates"].values()))

    def test_clock_failures_are_terminal_before_the_next_frame(self):
        for name, maximum in (("clock_regression", 0), ("clock_failure", 0),
                              ("callback_clock_regression", 4)):
            with self.subTest(name=name):
                path = self.temp_path / name
                path.mkdir()
                result = self.run_stub(name, path)
                self.assertEqual(result["status"], -203)
                self.assertEqual(result["extra_status"], result["status"])
                self.assertLessEqual(result["feed_stub_calls"], maximum)
                self.assertIn(b'"kind":"failure"', (path / "journal.jsonl").read_bytes())

    def test_short_writes_retain_original_partial_bytes_without_retry(self):
        for name, maximum in (("pcm_short", 0), ("journal_short_start", 0), ("journal_short_callback", 4)):
            with self.subTest(name=name):
                path = self.temp_path / name
                path.mkdir()
                result = self.run_stub(name, path)
                self.assertEqual(result["status"], -202)
                self.assertLessEqual(result["feed_stub_calls"], maximum)
                self.assertEqual(json.loads((path / "outcome.json").read_text())["status"], "FAILED")
                originals = {p.name: p.read_bytes() for p in path.iterdir()}
                with self.assertRaises(subprocess.CalledProcessError):
                    self.run_stub(name, path)
                self.assertEqual(originals, {p.name: p.read_bytes() for p in path.iterdir()})
                if name == "pcm_short":
                    self.assertEqual(len(originals["input.s16le"]), 318)

    def test_gap_drop_and_reset_are_terminal_without_runtime_repair(self):
        for name in ("gap", "drop", "reset", "capture_gap"):
            with self.subTest(name=name):
                path = self.temp_path / name
                path.mkdir()
                result = self.run_stub(name, path)
                self.assertEqual(result["status"], -204)
                self.assertLessEqual(result["feed_stub_calls"], 1 if name == "capture_gap" else 0)
                self.assertIn(b'"kind":"discontinuity"', (path / "journal.jsonl").read_bytes())

    def test_actual_startup_and_feed_failure_returns_are_preserved(self):
        for name, actual in (("startup_failure", -101), ("runtime_failure", -104), ("wrong_callback", 0)):
            with self.subTest(name=name):
                path = self.temp_path / name
                path.mkdir()
                result = self.run_stub(name, path)
                self.assertEqual(result["status"], -205)
                self.assertEqual(result["runtime_status"], actual)
                raw = json.loads((path / "outcome.json").read_text())
                self.assertEqual(raw["runtime_status"], actual)
                self.assertEqual(raw["capture_status"], -205)

    def test_real_edge_contract_and_complete_window_cannot_be_repaired(self):
        for name, status in (("missing_edge", -206), ("future_edge", -206),
                             ("duplicate_edge", -200), ("early_stop", -206),
                             ("idle_window", -206), ("future_interval", -203), ("abort", -201)):
            with self.subTest(name=name):
                path = self.temp_path / name
                path.mkdir()
                result = self.run_stub(name, path)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["extra_status"], status)
        path = self.temp_path / "no-restart"
        path.mkdir()
        result = self.run_stub("no_restart", path)
        self.assertEqual((result["status"], result["extra_status"], result["startup_stub_calls"]), (0, -201, 1))

    def test_posix_example_seals_actual_files_with_stubbed_clock_and_runtime(self):
        path = self.temp_path / "posix-original"
        result = self.run_stub("posix", path, event=0)
        self.assertEqual(result["status"], 0)
        data = capture.read_journal(path / "journal.jsonl", path / "input.s16le", mode="resource")
        self.assertEqual(data["samples"], 16000)
        raw = json.loads((path / "outcome.json").read_text())
        self.assertEqual(raw["journal_sha256"], digest(path / "journal.jsonl"))
        self.assertEqual(raw["pcm_sha256"], digest(path / "input.s16le"))
        self.assertEqual(raw["status"], "COMPLETE")
        old = {p.name: digest(p) for p in path.iterdir()}
        rejected = self.run_stub("posix", path, event=0)
        self.assertEqual((rejected["status"], rejected["startup_stub_calls"]), (-202, 0))
        self.assertEqual(old, {p.name: digest(p) for p in path.iterdir()})

    def test_missing_or_duplicate_acquisitions_preserve_full_192_design(self):
        for mode in ("missing", "duplicate"):
            with self.subTest(mode=mode):
                self.index_doc = copy.deepcopy(self.index)
                rows = self.index_doc["runs"]["MERO"]["trials"]
                if mode == "missing":
                    rows.pop()
                else:
                    rows[1] = copy.deepcopy(rows[0])
                self.output = self.temp_path / mode
                with self.assertRaisesRegex(ValueError, "denominator|repeated"):
                    self.run_assembly()
                self.assertTrue((self.output / "FAILED.json").is_file())
                self.assertFalse((self.output / "evidence.json").exists())

    def test_invalid_identifier_stops_before_startup_and_remains_terminal(self):
        path = self.temp_path / "invalid-id"
        path.mkdir()
        result = self.run_stub("happy", path, case='invalid"case')
        self.assertEqual((result["status"], result["startup_stub_calls"], result["feed_stub_calls"]), (-200, 0, 0))
        self.assertEqual(result["extra_status"], -200)

    def test_g0_cannot_silently_treat_feed_timing_as_whole_product_timing(self):
        budget = json.loads((self.source / self.index_doc["resource_budget"]["path"]).read_text())
        del budget["block_measurement_scope"]
        self.index_doc["resource_budget"] = self.mutate_file("unbound-budget.json", json.dumps(budget).encode())
        plan = copy.deepcopy(self.plan)
        plan["resource_budget_sha256"] = self.index_doc["resource_budget"]["sha256"]
        self.plan_path = self.temp_path / "unbound-plan.json"
        self.plan_path.write_text(json.dumps(plan))
        self.plan_sha = digest(self.plan_path)
        self.index_doc["plan_sha256"] = self.plan_sha
        with self.assertRaisesRegex(ValueError, "measurement scope"):
            self.run_assembly()

    def test_resource_idle_time_cannot_replace_actual_capture_coverage(self):
        resource = self.index_doc["runs"]["MERO"]["resources"]
        rows = [json.loads(raw) for raw in (self.source / resource["journal"]["path"]).read_text().splitlines()]
        start = rows[0]["at_ns"]
        for row in rows:
            if row["kind"] == "block":
                row["capture_first_ns"] = start + row["sequence"] * 10_000
                row["capture_after_ns"] = row["capture_first_ns"] + 10_000
            elif row["kind"] == "complete":
                row["capture_after_ns"] = start + 1_000_000
        resource["journal"] = self.mutate_file("short-resource-capture.jsonl",
            ("".join(json.dumps(row) + "\n" for row in rows)).encode())
        result = json.loads((self.source / resource["outcome"]["path"]).read_text())
        result["journal_sha256"] = resource["journal"]["sha256"]
        resource["outcome"] = self.mutate_file("short-resource-outcome.json", json.dumps(result).encode())
        self.rebind_fixture_owner(resource)
        with self.assertRaisesRegex(ValueError, "recording interval does not cover G0"):
            self.run_assembly()

    def test_mixed_candidate_journal_is_rejected(self):
        self.index_doc["runs"]["MERO"]["trials"][0].update({key:
            self.index_doc["runs"]["VOSEN"]["trials"][0][key]
            for key in ("journal", "pcm", "outcome", "owner", "stdout", "stderr")})
        with self.assertRaisesRegex(ValueError, "binding differ"):
            self.run_assembly()

    def test_rebound_runtime_pcm_must_still_equal_original_afe_waveform(self):
        trial = self.index_doc["runs"]["MERO"]["trials"][0]
        raw = bytearray((self.source / trial["pcm"]["path"]).read_bytes())
        raw[4] = 1
        trial["pcm"] = self.mutate_file("different-input.s16le", raw)
        outcome = json.loads((self.source / trial["outcome"]["path"]).read_text())
        outcome["pcm_sha256"] = trial["pcm"]["sha256"]
        trial["outcome"] = self.mutate_file("different-outcome.json", json.dumps(outcome).encode())
        self.rebind_fixture_owner(trial)
        with self.assertRaisesRegex(ValueError, "original AFE PCM"):
            self.run_assembly()

    def test_incomplete_first_journal_is_retained_and_rejected(self):
        trial = self.index_doc["runs"]["MERO"]["trials"][0]
        original = (self.source / trial["journal"]["path"]).read_bytes()
        trial["journal"] = self.mutate_file("partial.jsonl", original[:-12])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.run_assembly()
        retained = self.output / ("original/" + trial["journal"]["path"])
        self.assertEqual(retained.read_bytes(), original[:-12])
        self.assertTrue((self.output / "FAILED.json").is_file())
        with self.assertRaisesRegex(ValueError, "new private output"):
            capture.assemble(self.plan_path, self.plan_sha, self.temp_path / "index.json",
                             digest(self.temp_path / "index.json"), self.source, self.output)

    def test_failed_outcome_cannot_be_hidden_by_a_complete_journal(self):
        trial = self.index_doc["runs"]["MERO"]["trials"][0]
        original = json.loads((self.source / trial["outcome"]["path"]).read_text())
        original["status"] = "FAILED"
        original["capture_status"] = -202
        trial["outcome"] = self.mutate_file("failed-outcome.json", json.dumps(original).encode())
        with self.assertRaisesRegex(ValueError, "outcome failed"):
            self.run_assembly()

    def test_complete_outcome_with_final_fsync_or_fclose_failure_is_rejected(self):
        for scenario in ("posix_fsync_failure", "posix_fclose_failure", "posix_fsync_failure_exit0"):
            with self.subTest(scenario=scenario):
                self.index_doc = copy.deepcopy(self.index)
                spec = self.index_doc["runs"]["MERO"]["resources"]
                path = self.source / (self.temp_path.name + "-" + scenario)
                result = self.run_stub(scenario, path, session=spec["session_id"], event=0)
                expected_exit = 0 if scenario.endswith("exit0") else 1
                self.assertEqual((result["status"], result["fault_hit"], result["process_exit_code"]), (-202, 1, expected_exit))
                refs = self.refs(path)
                raw_outcome = (path / "outcome.json").read_bytes()
                self.assertEqual(json.loads(raw_outcome)["status"], "COMPLETE")
                self.assertEqual(json.loads(raw_outcome)["capture_status"], 0)
                # The original outcome-only check would accept these complete
                # bytes; the mandatory separately observed terminal return will not.
                parsed = capture.read_journal(path / "journal.jsonl", path / "input.s16le", mode="resource")
                capture.outcome(path / "outcome.json", parsed, refs["journal"], refs["pcm"])
                spec.update(refs)
                self.output = self.temp_path / scenario
                with self.assertRaisesRegex(ValueError, "external owner observed failure|final API return failed"):
                    self.run_assembly()
                self.assertEqual((self.output / ("original/" + refs["outcome"]["path"])).read_bytes(), raw_outcome)
                self.assertTrue((self.output / "FAILED.json").is_file())
                self.assertFalse((self.output / "evidence.json").exists())

    def test_actual_nonzero_or_signal_after_complete_return_is_rejected(self):
        for scenario, code in (("nonzero_after_terminal", 9), ("signal_after_terminal", -15)):
            with self.subTest(scenario=scenario):
                self.index_doc = copy.deepcopy(self.index)
                trial = self.index_doc["runs"]["MERO"]["trials"][0]
                path = self.source / (self.temp_path.name + "-" + scenario); path.mkdir()
                result = self.run_stub(scenario, path, case=trial["case_id"], event=1)
                self.assertEqual((result["capture_status"], result["process_exit_code"]), (0, code))
                trial.update(self.refs(path))
                self.output = self.temp_path / scenario
                with self.assertRaisesRegex(ValueError, "external owner observed failure"):
                    self.run_assembly()

    def test_missing_duplicate_and_mismatched_terminal_records_are_rejected(self):
        for variant in ("missing", "duplicate", "wrong_session"):
            with self.subTest(variant=variant):
                self.index_doc = copy.deepcopy(self.index)
                trial = self.index_doc["runs"]["MERO"]["trials"][0]
                raw = (self.source / trial["stdout"]["path"]).read_bytes()
                if variant == "wrong_session":
                    document = json.loads(raw); document["session_id"] = "other-session"
                    raw = json.dumps(document).encode()
                else:
                    raw = b"" if variant == "missing" else raw + raw
                self.rebind_fixture_owner(trial, stdout=raw)
                self.output = self.temp_path / variant
                with self.assertRaisesRegex(ValueError, "terminal return"):
                    self.run_assembly()

    def test_external_owner_is_mandatory_even_when_all_original_files_are_complete(self):
        del self.index_doc["runs"]["MERO"]["trials"][0]["owner"]
        with self.assertRaisesRegex(ValueError, "external process owner"):
            self.run_assembly()

    def test_installed_capture_target_and_posix_example_compile_without_running_models(self):
        cmake = shutil.which(os.environ.get("KWS_CAPTURE_CMAKE", "cmake"))
        self.assertIsNotNone(cmake, "CMake is required for the installed capture package contract")
        build = self.temp_path / "build"
        prefix = self.temp_path / "installed"
        subprocess.run([cmake, "-S", str(V7), "-B", str(build), "-DBUILD_TESTING=OFF",
                        "-DCMAKE_INSTALL_PREFIX=" + str(prefix)], check=True, capture_output=True, text=True)
        subprocess.run([cmake, "--build", str(build), "--target", "EnglishKwsV7Capture",
                        "v7_capture_posix_example", "--parallel", "2"],
                       check=True, capture_output=True, text=True)
        subprocess.run([cmake, "--install", str(build)], check=True, capture_output=True, text=True)
        consumer = self.temp_path / "consumer"
        consumer.mkdir()
        (consumer / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\nproject(CaptureConsumer C)\n"
            "find_package(EnglishKwsV7 CONFIG REQUIRED)\nadd_executable(consumer main.c)\n"
            "target_link_libraries(consumer PRIVATE EnglishKwsV7::capture)\n")
        (consumer / "main.c").write_text(
            '#include "v7_capture.h"\n'
            'static int (*volatile entry)(en_v7_capture *) = en_v7_capture_finish;\n'
            'int main(void) { return entry == 0; }\n')
        target = self.temp_path / "consumer-build"
        subprocess.run([cmake, "-S", str(consumer), "-B", str(target),
                        "-DCMAKE_PREFIX_PATH=" + str(prefix)], check=True, capture_output=True, text=True)
        subprocess.run([cmake, "--build", str(target), "--parallel", "2"],
                       check=True, capture_output=True, text=True)
        subprocess.run([str(target / "consumer")], check=True, capture_output=True, text=True)


class ProcessOwnerLifecycle(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix="v7-owner-process-case-")
        self.addCleanup(self.temp.cleanup)
        self.temp_path = Path(self.temp.name)

    def test_owner_timeout_is_saved_without_a_second_process_attempt(self):
        output = self.temp_path / "timed-owner"
        result = owner.observe([sys.executable, "-I", "-S", "-B", "-c", "import time; time.sleep(5)"],
                                self.temp_path / "no-capture", output, .05)
        self.assertEqual(result["termination"], "timeout")
        self.assertNotEqual(result["process_exit_code"], 0)
        self.assertFalse(result["automatic_retry"])
        self.assertTrue(result["process_tree"]["all_owned_terminated"])
        self.assertEqual(result["process_tree"]["remaining_live"], [])
        self.assertTrue((output / "stdout.bin").is_file())
        self.assertTrue((output / "stderr.bin").is_file())
        with self.assertRaises(FileExistsError):
            owner.observe([sys.executable, "-c", "raise SystemExit(0)"], self.temp_path, output, 1)

    def test_owner_reaps_exit_zero_background_descendant_without_touching_unrelated_process(self):
        with subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", "import time; time.sleep(30)"]) as unrelated:
            try:
                result = self.run_process_tree_case("exit_zero")
                self.assertEqual((result["process_exit_code"], result["termination"]), (0, "owned_descendants_after_exit"))
                self.assertTrue(result["process_tree"]["all_owned_terminated"])
                self.assertEqual(result["process_tree"]["remaining_live"], [])
                self.assertNotIn(unrelated.pid, [r["pid"] for r in result["process_tree"]["tracked"]])
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate()
                unrelated.wait(timeout=3)

    def test_owner_cancel_and_timeout_clean_the_entire_owned_tree(self):
        for mode in ("cancel", "timeout"):
            with self.subTest(mode=mode):
                result = self.run_process_tree_case(mode)
                self.assertEqual(result["termination"], "interrupted" if mode == "cancel" else "timeout")
                self.assertTrue(result["process_tree"]["all_owned_terminated"])
                self.assertEqual(result["process_tree"]["remaining_live"], [])
                self.assertGreaterEqual(len(result["process_tree"]["tracked"]), 2)

    def run_process_tree_case(self, mode):
        folder = self.temp_path / mode; folder.mkdir()
        marker = folder / "descendant.json"
        child = folder / "child.py"
        child.write_text(
            "import json,os,signal,sys,time\n"
            "from pathlib import Path\n"
            "pid=os.fork()\n"
            "if pid==0:\n"
            " os.setsid()\n"
            " signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
            " fields=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()\n"
            " Path(sys.argv[1]).write_text(json.dumps({'pid':os.getpid(),'start_ticks':int(fields[19])}))\n"
            " while True:\n"
            "  os.write(1,b'owned background output\\n')\n"
            "  time.sleep(.01)\n"
            "if sys.argv[2]=='exit_zero':\n"
            " raise SystemExit(0)\n"
            "while True: time.sleep(.01)\n")
        command = [sys.executable, "-I", "-S", "-B", str(V7 / "capture_process_owner.py"),
                   "--capture-directory", str(folder / "no-real-capture"), "--output", str(folder / "owner"),
                   "--timeout-seconds", ".2" if mode == "timeout" else "5", "--",
                   sys.executable, "-I", "-S", "-B", str(child), str(marker), mode]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            if mode == "cancel":
                deadline = time.monotonic() + 3
                while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(marker.is_file())
                process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=8)
            self.assertEqual(process.returncode, 2, stderr.decode())
            result = json.loads(stdout)
            self.assertFalse(result["automatic_retry"])
            if marker.exists():
                identity = json.loads(marker.read_text())
                current = owner.process_stat(identity["pid"])
                self.assertTrue(current is None or current["start_ticks"] != identity["start_ticks"])
            before = digest(folder / "owner/stdout.bin")
            time.sleep(.05)
            self.assertEqual(digest(folder / "owner/stdout.bin"), before)
            return result
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                process.communicate(timeout=8)
            # A deliberately broken future owner must not leak this fixture's
            # background process. Assert above first; then clean only its
            # exact saved PID/start-time identity with a fresh pidfd.
            if marker.exists():
                identity = json.loads(marker.read_text())
                current = owner.process_stat(identity["pid"])
                if current is not None and current["start_ticks"] == identity["start_ticks"]:
                    fd = os.pidfd_open(identity["pid"], 0)
                    try:
                        current = owner.process_stat(identity["pid"])
                        if current is not None and current["start_ticks"] == identity["start_ticks"]:
                            signal.pidfd_send_signal(fd, signal.SIGKILL, None, 0)
                    finally:
                        os.close(fd)


if __name__ == "__main__":
    unittest.main()
