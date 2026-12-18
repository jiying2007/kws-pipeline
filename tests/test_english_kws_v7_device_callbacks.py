"""Synthetic clock and PCM fixtures only. No physical product or device is exercised."""

import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
import score_device_callbacks as score
from runtime_soak_contract import CPU_MEASUREMENT_CONTRACT_ID, CPU_PERCENT_SEMANTICS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(root, path, obj):
    p = root / path
    p.write_text(json.dumps(obj, sort_keys=True) + "\n")
    return {"path": path, "sha256": score.sha256_file(p)}


def lines(root, path, rows):
    p = root / path
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"path": path, "sha256": score.sha256_file(p)}


def wav(root, i, channels):
    path = root / f"{i}-{channels}.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(struct.pack("<h", i + 1) + bytes(32000 * channels - 2))
    return {"path": path.name, "sha256": score.sha256_file(path)}


def callback_row(word, offsets):
    return {
        "start_ns": 0,
        "source_end_ns": 200 * score.MS,
        "stop_ns": 1000 * score.MS,
        "alignment": "gpio",
        "clock_id": "device-clock",
        "callbacks": [
            {
                "sequence": i,
                "callback_ns": (200 + delta) * score.MS,
                "clock_id": "device-clock",
                "keyword_id": score.CANDIDATES[word][1],
            }
            for i, delta in enumerate(offsets)
        ],
    }


def fixture(root):
    setup = {
        "board_id": "fixture-ssc305",
        "soc": "SSC305",
        "board_revision": "fixture",
        "product_load": "fixture-load",
        "hardware_stratum": "fixture-unit",
        "frontend_sha256": "3" * 64,
        "firmware_sha256": "4" * 64,
        "sample_rate_hz": 16000,
    }
    cases = []
    recordings = {}
    bindings = {}
    runs = {}
    traces = {}
    for i, (word, dist, bearing, state, repeat) in enumerate(
        itertools.product(
            score.WORDS, score.DISTANCES, (0, 90, 180, 270), score.STATES, (1, 2)
        )
    ):
        ident = f"fixture-{i}"
        cases.append(
            dict(
                id=ident,
                word=word,
                distance_m=dist,
                bearing_deg=bearing,
                state=state,
                repeat=repeat,
                room="fixture-room",
                background_db=44,
                device_playback=False,
                mother_sha256=digest(ident.encode()),
            )
        )
        recordings[ident] = (wav(root, i, 2), wav(root, i, 1))
    budget = {
        "schema": "ssc305-v7-g0-budget-v1",
        "bsp_owner": "fixture-bsp",
        "setup": setup,
        "measurement_contract_id": CPU_MEASUREMENT_CONTRACT_ID,
        "limits": {
            "max_cpu_percent": 25,
            "max_peak_rss_kib": 64,
            "max_block_ns": 10_000_000,
            "min_soak_hours": 1 / 3600,
        },
    }
    budget_ref = save(root, "budget.json", budget)
    for word in score.WORDS:
        kid = score.CANDIDATES[word][1]
        pack = digest(word.encode())
        binary = score.RECORD.pack(
            b"KWV7BND1",
            kid,
            200,
            450,
            pack.encode(),
            setup["frontend_sha256"].encode(),
            setup["firmware_sha256"].encode(),
        )
        b = root / (word + ".bin")
        b.write_bytes(binary)
        bindings[word] = digest(binary)
        trace = []
        for r in cases:
            raw, afe = recordings[r["id"]]
            trial = callback_row(word, [300] if r["word"] == word else [])
            trace.append(
                dict(
                    trial,
                    case_id=r["id"],
                    observed={
                        k: r[k]
                        for k in (
                            "distance_m",
                            "bearing_deg",
                            "state",
                            "room",
                            "background_db",
                            "device_playback",
                        )
                    },
                    mother_sha256=r["mother_sha256"],
                    loaded_binding_sha256=bindings[word],
                    dual_mic=raw,
                    afe_output=afe,
                )
            )
        traces[word] = trace
        session = word + "-fixture-session"
        soak = {
            "session_id": session,
            "schema_version": 3,
            "completed_requested_duration": True,
            "measurement_contract_id": CPU_MEASUREMENT_CONTRACT_ID,
            "cpu_percent_semantics": CPU_PERCENT_SEMANTICS,
            "requested_hours": 1 / 3600,
            "elapsed_seconds": 1.0,
            "elapsed_hours": 1 / 3600,
            "initial_cpu_seconds": 0,
            "process_cpu_seconds": 0.25,
            "wall_seconds": 1,
            "cpu_capacity_count": 1,
            "max_thread_count": 2,
            "average_cpu_percent": 25,
            "audio_seconds": None,
            "cpu_seconds_per_audio_second": None,
            "max_rss_kib": 64,
            "samples": [
                {"elapsed_s": 1, "cpu_seconds": 0.25, "thread_count": 2, "rss_kib": 64}
            ],
        }
        resources = {
            "session_id": session,
            "setup": setup,
            "runtime_soak": dict(
                save(root, word + "-soak.json", soak), session_id=session
            ),
            "blocks": dict(
                lines(
                    root,
                    word + "-blocks.jsonl",
                    [
                        {
                            "sequence": i,
                            "session_id": session,
                            "samples": 160,
                            "processing_ns": 10_000_000,
                            "dropped_samples": 0,
                            "resets": 0,
                        }
                        for i in range(100)
                    ],
                ),
                session_id=session,
            ),
        }
        runs[word] = {
            "startup_status": 0,
            "binding": {"path": b.name, "sha256": bindings[word]},
            "loaded_binding_sha256": bindings[word],
            "loaded_pack_sha256": pack,
            "trials": lines(root, word + ".jsonl", trace),
            "resources": resources,
        }
    plan = {
        "schema": "ssc305-v7-room-plan-v1",
        "setup": setup,
        "binding_sha256": bindings,
        "resource_budget_sha256": budget_ref["sha256"],
        "bearings_deg": [0, 90, 180, 270],
        "cases": cases,
    }
    pin = save(root, "plan.json", plan)["sha256"]
    index = {
        "schema": "ssc305-v7-callback-evidence-v1",
        "origin": "synthetic-test-fixture",
        "plan_sha256": pin,
        "setup": setup,
        "runs": runs,
        "resource_budget": budget_ref,
    }
    return plan, index, traces


def scored_fixture(root, fixture_pack_digests=None):
    plan, index, traces = fixture(root)
    plan["schema"] = score.SCORED_PLAN
    index["schema"] = "ssc305-v7-callback-evidence-v2"
    budget = json.loads((root / "budget.json").read_text())
    budget["limits"].update(max_capture_cadence_error_ns=1,
                            max_capture_clock_drift_ppm=0, max_soak_edge_ns=0)
    index["resource_budget"] = save(root, "budget.json", budget)
    plan["resource_budget_sha256"] = index["resource_budget"]["sha256"]
    for word, entry in index["runs"].items():
        kid = score.CANDIDATES[word][1]
        pack = (fixture_pack_digests or {}).get(word, entry["loaded_pack_sha256"])
        entry["loaded_pack_sha256"] = pack
        raw = score.SCORED_RECORD.pack(
            b"KWV7S001", kid, 3, 10 + kid, 450, .25 * kid, .125,
            pack.encode(), plan["setup"]["frontend_sha256"].encode(),
            plan["setup"]["firmware_sha256"].encode(),
        )
        seal_binding(root, plan, index, traces, word, raw)
        session = entry["resources"]["session_id"]
        soak_path = word + "-soak.json"
        soak = json.loads((root / soak_path).read_text())
        soak["monotonic_window"] = dict(clock_id="paced-input-clock", start_ns=0, stop_ns=1_000_000_000)
        entry["resources"]["runtime_soak"].update(save(root, soak_path, soak))
        entry["resources"]["producer_seal"] = save(
            root, word + "-producer-seal.json",
            dict(schema="ssc305-v7-producer-seal-v1", session_id=session,
                 clock_id="paced-input-clock", capture_epoch=42, produced_blocks=100,
                 produced_frames=16000, loss_seen=False),
        )
        entry["resources"]["blocks"] = dict(
            lines(root, word + "-scored-blocks.jsonl", paced_blocks(session, entry["loaded_binding_sha256"])),
            session_id=session, clock_id="paced-input-clock",
        )
    index["plan_sha256"] = save(root, "plan.json", plan)["sha256"]
    return plan, index, traces


def seal_binding(root, plan, index, traces, word, raw):
    b = root / (word + ".bin")
    b.write_bytes(raw)
    pin = digest(raw)
    entry = index["runs"][word]
    entry["binding"] = {"path": b.name, "sha256": pin}
    entry["loaded_binding_sha256"] = pin
    plan["binding_sha256"][word] = pin
    for row in traces[word]:
        row["loaded_binding_sha256"] = pin
    entry["trials"] = lines(root, word + ".jsonl", traces[word])


def paced_blocks(session, binding):
    return [
        {
            "sequence": i,
            "capture_epoch": 42,
            "first_sample": 160 * i,
            "session_id": session,
            "clock_id": "paced-input-clock",
            "loaded_binding_sha256": binding,
            "samples": 160,
            "processing_ns": 10_000_000,
            "ready_ns": i * 10_000_000,
            "processing_start_ns": i * 10_000_000,
            "processing_complete_ns": (i + 1) * 10_000_000,
            "dropped_samples": 0,
            "resets": 0,
        }
        for i in range(100)
    ]


class DeviceCallbacks(unittest.TestCase):
    def test_inclusive_window_early_late_duplicates_and_one_to_one(self):
        row = callback_row("MERO", [-101, -100, -5, 750, 751])
        s = score.measure_trial(row, "MERO", "MERO")
        self.assertEqual(
            (
                s["latency_ns"],
                s["early"],
                s["too_early"],
                s["duplicates"],
                s["late"],
                s["misses"],
            ),
            (-5 * score.MS, 3, 1, 2, 1, 0),
        )
        wrong = score.measure_trial(row, "MERO", "VOSEN")
        self.assertEqual(
            (
                wrong["wrong_word_callbacks"],
                wrong["wrong_word_in_window"],
                wrong["latency_ns"],
            ),
            (5, 3, None),
        )
        self.assertEqual(
            score.measure_trial(callback_row("MERO", [750]), "MERO", "MERO")[
                "latency_ns"
            ],
            750 * score.MS,
        )
        self.assertEqual(
            score.measure_trial(callback_row("MERO", [-101, 751]), "MERO", "MERO")[
                "misses"
            ],
            1,
        )

    def test_no_trigger_rate_and_fixed_percentiles(self):
        def metrics(deltas):
            return score.summarize(
                [
                    score.measure_trial(callback_row("MERO", v), "MERO", "MERO")
                    for v in deltas
                ]
            )

        self.assertTrue(metrics([[500]] * 29 + [[]] * 3)["target_metrics_pass"])
        self.assertFalse(metrics([[500]] * 28 + [[]] * 4)["target_metrics_pass"])
        self.assertFalse(metrics([[100]] * 29 + [[501]] * 3)["target_metrics_pass"])
        self.assertEqual(metrics([[100]] * 29 + [[501]] * 3)["p50_ms"], 100)
        self.assertIsNone(metrics([[]] * 32)["p99_ms"])

    def test_synchronized_callback_clock_and_complete_window_required(self):
        row = callback_row("VOSEN", [1])
        row["callbacks"][0]["clock_id"] = "keyword-sample-counter"
        with self.assertRaises(ValueError):
            score.measure_trial(row, "VOSEN", "VOSEN")
        row = callback_row("VOSEN", [])
        row["stop_ns"] = 949 * score.MS
        with self.assertRaises(ValueError):
            score.measure_trial(row, "VOSEN", "VOSEN")
        row = callback_row("MERO", [4, 3])
        with self.assertRaises(ValueError):
            score.measure_trial(row, "MERO", "MERO")

    def test_source_only_cli_and_identical_suite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, index, traces = fixture(root)
            pin = save(root, "evidence.json", index)["sha256"]
            out = root / "report.json"
            source = ROOT / "research/english_kws_v7/score_device_callbacks.py"
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    source,
                    "--plan",
                    root / "plan.json",
                    "--plan-sha256",
                    index["plan_sha256"],
                    "--bundle",
                    root,
                    "--evidence-sha256",
                    pin,
                    "--output",
                    out,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(out.read_bytes())
            self.assertFalse(report["shipping_approved"])
            self.assertEqual(report["origin"], "synthetic-test-fixture")
            for word in score.WORDS:
                self.assertTrue(report["candidates"][word]["numeric_gate_passed"])
                self.assertEqual(
                    report["candidates"][word]["distance_m"]["5"]["matched"], 32
                )

            def evaluate(override):
                digest = save(root, "evidence.json", override)["sha256"]
                return score.score(
                    root / "plan.json", index["plan_sha256"], root, digest
                )

            absent = copy.deepcopy(index)
            absent.pop("resource_budget")
            r = evaluate(absent)
            self.assertTrue(r["candidates"]["MERO"]["performance_passed"])
            self.assertFalse(r["candidates"]["MERO"]["numeric_gate_passed"])
            shared = copy.deepcopy(index)
            shared["runs"]["VOSEN"]["resources"] = shared["runs"]["MERO"]["resources"]
            with self.assertRaisesRegex(ValueError, "resource session reused"):
                evaluate(shared)
            other_soc = copy.deepcopy(plan)
            other_soc["setup"]["soc"] = "unrelated-device"
            with self.assertRaisesRegex(ValueError, "SSC305"):
                score.validate_plan(other_soc)
            rejected = copy.deepcopy(index)
            rejected["runs"]["MERO"]["startup_status"] = 1
            with self.assertRaisesRegex(ValueError, "device-start"):
                evaluate(rejected)
            word = "MERO"
            incorrect = copy.deepcopy(index)
            incorrect["runs"][word]["loaded_pack_sha256"] = "9" * 64
            with self.assertRaisesRegex(ValueError, "runtime tuple"):
                evaluate(incorrect)
            broken = copy.deepcopy(traces[word])
            broken[1]["afe_output"] = broken[0]["afe_output"]
            bad = copy.deepcopy(index)
            bad["runs"][word]["trials"] = lines(root, "changed.jsonl", broken)
            with self.assertRaisesRegex(ValueError, "different audio"):
                evaluate(bad)
            bad = copy.deepcopy(index)
            bad["runs"][word]["trials"] = lines(root, "missing.jsonl", traces[word][1:])
            with self.assertRaisesRegex(ValueError, "missing physical trial"):
                evaluate(bad)
            res = copy.deepcopy(index)
            session = res["runs"][word]["resources"]["session_id"]
            blk = [
                {
                    "sequence": 0,
                    "session_id": session,
                    "samples": 160,
                    "processing_ns": 10_000_001,
                    "dropped_samples": 1,
                    "resets": 1,
                }
            ]
            res["runs"][word]["resources"]["blocks"] = dict(
                lines(root, "violations.jsonl", blk), session_id=session
            )
            mixed = evaluate(res)
            self.assertEqual(mixed["candidates_meeting_numeric_gates"], ["VOSEN"])
            z = mixed["candidates"][word]["resources"]
            self.assertFalse(z["passed"])
            self.assertEqual(z["metrics"]["deadline_violations"], 1)
            self.assertFalse(z["checks"]["soak"])
            self.assertFalse(z["checks"]["longest_block"])
            plan["cases"][0]["repeat"] = 2
            with self.assertRaisesRegex(ValueError, "192-cell"):
                score.validate_plan(plan)


    def test_scored_room_unchanged_callback_metrics_and_queue_deadline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, index, _ = fixture(root)
            legacy = score.score(root / "plan.json", index["plan_sha256"], root,
                                 save(root, "evidence.json", index)["sha256"])
            plan, index, _ = scored_fixture(root)

            def evaluate():
                ref = save(root, "evidence.json", index)
                return score.score(root / "plan.json", index["plan_sha256"], root, ref["sha256"])

            report = evaluate()
            self.assertEqual(report["schema"], "ssc305-v7-callback-readback-v2")
            self.assertEqual(report["candidate_replays"], 384)
            self.assertFalse(report["shipping_approved"])
            for word in score.WORDS:
                row = report["candidates"][word]
                self.assertEqual(row["distance_m"], legacy["candidates"][word]["distance_m"])
                self.assertTrue(row["numeric_gate_passed"])
                self.assertEqual(row["binding_sha256"], plan["binding_sha256"][word])
                self.assertEqual(row["working_point"]["score_threshold"], .25 * score.CANDIDATES[word][1])
                self.assertEqual(row["resources"]["metrics"]["max_ready_to_complete_ns"], 10_000_000)
            resources = index["runs"]["MERO"]["resources"]
            session = resources["session_id"]
            blocks = paced_blocks(session, plan["binding_sha256"]["MERO"])
            blocks[1]["ready_ns"] -= 1
            resources["blocks"].update(lines(root, "queue-wait.jsonl", blocks))
            result = evaluate()["candidates"]["MERO"]
            self.assertEqual(result["resources"]["metrics"]["max_queue_wait_ns"], 1)
            self.assertEqual(result["resources"]["metrics"]["deadline_violations"], 0)
            self.assertEqual(result["resources"]["metrics"]["paced_deadline_violations"], 1)
            self.assertFalse(result["numeric_gate_passed"])
            blocks[1]["processing_start_ns"] -= 1
            blocks[1]["processing_complete_ns"] -= 1
            resources["blocks"].update(lines(root, "overlap.jsonl", blocks))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                evaluate()

    def test_scored_drain_is_bound_to_measured_process_and_completed_blocks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, index, _ = scored_fixture(root)
            entry = index["runs"]["MERO"]
            ref = entry["resources"]["runtime_soak"]
            raw = json.loads((root / ref["path"]).read_text())
            raw.update(pid=42, termination_returncode=0)
            good = dict(protocol="linux-fd-dar-v2", ack_pid=42, request_ns=950_000_000,
                        ack_ns=1_000_000_000, release_ns=1_000_000_001)

            def evaluate(drain):
                ref.update(save(root, ref["path"], dict(raw, drain=drain)))
                index_ref = save(root, "evidence.json", index)
                return score.score(root / "plan.json", index["plan_sha256"], root, index_ref["sha256"])

            self.assertTrue(evaluate(good)["candidates"]["MERO"]["numeric_gate_passed"])
            for key, value, reason in (
                ("protocol", "linux-fd-dar-v1", "unsupported scored drain"),
                ("ack_pid", 43, "measured process"),
                ("ack_ns", 999_999_999, "continued after drain"),
                ("release_ns", 999_999_999, "monotonic soak window"),
            ):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                    evaluate(dict(good, **{key: value}))

    def test_scored_resource_rejects_burst_clock_splice_and_other_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, index, _ = scored_fixture(root)
            entry = index["runs"]["MERO"]
            resources = entry["resources"]

            def evaluate(blocks):
                resources["blocks"].update(lines(root, "modified-blocks.jsonl", blocks))
                ref = save(root, "evidence.json", index)
                return score.score(root / "plan.json", index["plan_sha256"], root, ref["sha256"])

            good = paced_blocks(resources["session_id"], entry["loaded_binding_sha256"])
            burst = [dict(row, ready_ns=i, processing_start_ns=i,
                          processing_complete_ns=i + 1, processing_ns=1)
                     for i, row in enumerate(good)]
            result = evaluate(burst)["candidates"]
            self.assertTrue(result["VOSEN"]["numeric_gate_passed"])
            self.assertFalse(result["MERO"]["numeric_gate_passed"])
            self.assertEqual(result["MERO"]["resources"]["metrics"]["deadline_violations"], 0)
            self.assertEqual(result["MERO"]["resources"]["metrics"]["producer_cadence_violations"], 99)
            self.assertFalse(result["MERO"]["resources"]["checks"]["cpu_audio_window"])

            # Avoid reliance on endpoint checks: compress each pair but keep overall span,
            # complete by the old deadline and keep all CPU samples/identities.
            interior = [dict(row) for row in good]
            for i in range(1, 99, 2):
                interior[i-1]["processing_complete_ns"] -= 5_000_000
                interior[i-1]["processing_ns"] -= 5_000_000
                for key in ("ready_ns", "processing_start_ns"):
                    interior[i][key] -= 5_000_000
                interior[i]["processing_complete_ns"] -= 5_000_000
            result = evaluate(interior)["candidates"]["MERO"]["resources"]
            self.assertEqual(result["metrics"]["paced_deadline_violations"], 0)
            self.assertTrue(result["checks"]["cpu_audio_window"])
            self.assertFalse(result["checks"]["capture_cadence"])

            drifted = [dict(row, ready_ns=row["ready_ns"] + i,
                            processing_start_ns=row["processing_start_ns"] + i,
                            processing_complete_ns=row["processing_complete_ns"] + i - 99,
                            processing_ns=row["processing_ns"] - 99)
                       for i, row in enumerate(good)]
            result = evaluate(drifted)["candidates"]["MERO"]["resources"]
            self.assertEqual(result["metrics"]["producer_cadence_violations"], 0)
            self.assertTrue(result["checks"]["cpu_audio_window"])
            self.assertFalse(result["checks"]["capture_cadence"])

            fake = [dict(row) for row in good]
            fake[51]["loaded_binding_sha256"] = plan["binding_sha256"]["VOSEN"]
            with self.assertRaisesRegex(ValueError, "different loaded binding"):
                evaluate(fake)
            shifted = [dict(row, **{k: row[k] + 1_000_000_000 for k in
                       ("ready_ns", "processing_start_ns", "processing_complete_ns")}) for row in good]
            with self.assertRaisesRegex(ValueError, "outside the CPU sampling window"):
                evaluate(shifted)

            p = root / "MERO-soak.json"
            soak = json.loads(p.read_text())
            soak["monotonic_window"]["stop_ns"] += 2
            resources["runtime_soak"].update(save(root, p.name, soak))
            with self.assertRaisesRegex(ValueError, "disagrees with the monotonic soak window"):
                evaluate(good)

    def test_producer_gap_and_tail_are_not_hidden_by_sequential_consumer_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, index, _ = scored_fixture(root)
            entry = index["runs"]["MERO"]
            resource = entry["resources"]
            ref = resource["producer_seal"]
            producer = json.loads((root / ref["path"]).read_text())

            def evaluate():
                pin = save(root, "evidence.json", index)["sha256"]
                return score.score(root / "plan.json", index["plan_sha256"], root, pin)

            self.assertTrue(evaluate()["candidates"]["MERO"]["numeric_gate_passed"])
            clean = paced_blocks(resource["session_id"], entry["loaded_binding_sha256"])
            sequential = [dict(row) for row in clean]
            for row in sequential[50:]:
                row["first_sample"] += 160
            resource["blocks"].update(lines(root, "commit-seq-still-continuous.jsonl", sequential))
            with self.assertRaisesRegex(ValueError, "producer sample gap"):
                evaluate()
            resource["blocks"].update(lines(root, "delivered-still-continuous.jsonl", clean))

            # Last produced block never reaches the subscriber: all delivered rows
            # still look exact, no downstream error, no missing sequence number.
            tail = dict(producer, produced_blocks=101, produced_frames=16160)
            resource["producer_seal"] = save(root, "tail.json", tail)
            report = evaluate()["candidates"]
            self.assertFalse(report["MERO"]["numeric_gate_passed"])
            self.assertTrue(report["VOSEN"]["numeric_gate_passed"])
            self.assertTrue(report["MERO"]["resources"]["checks"]["continuity"])
            self.assertFalse(report["MERO"]["resources"]["checks"]["producer_continuity"])

            # An upstream XRUN can be reported even without a verifiable frame count.
            resource["producer_seal"] = save(root, "loss.json", dict(producer, loss_seen=True))
            result = evaluate()["candidates"]["MERO"]
            self.assertFalse(result["numeric_gate_passed"])
            self.assertTrue(result["resources"]["metrics"]["producer_loss_seen"])

            resource["producer_seal"] = save(root, "wrong.json", dict(producer, capture_epoch=43))
            with self.assertRaisesRegex(ValueError, "different capture epoch"):
                evaluate()
            resource["producer_seal"] = save(root, "wrong.json", dict(producer, clock_id="elsewhere"))
            with self.assertRaisesRegex(ValueError, "different session or clock"):
                evaluate()
            del resource["producer_seal"]
            with self.assertRaisesRegex(ValueError, "missing independent producer seal"):
                evaluate()

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux clock SDK consumer")
    def test_relocated_sdk_links_external_c_and_cxx_owners(self):
        cmake = shutil.which("cmake")
        if not cmake or not shutil.which(os.environ.get("CXX", "c++")):
            self.skipTest("CMake and a C++ compiler are required for installed SDK linkage")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = ROOT / "research/english_kws_v7"
            build, first, relocated = (root / name for name in ("build", "install", "relocated"))

            def run(*argv):
                p = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=120)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

            run(cmake, "-S", str(source), "-B", str(build), "-DBUILD_TESTING=OFF",
                "-DCMAKE_BUILD_TYPE=Release")
            run(cmake, "--build", str(build), "--parallel", "2")
            run(cmake, "--install", str(build), "--prefix", str(first))
            first.rename(relocated)
            consumer = root / "consumer"
            run(cmake, "-S", str(source / "tests/consumer"), "-B", str(consumer),
                "-DCMAKE_BUILD_TYPE=Release", "-DEN_V7_TEST_CXX_CONSUMER=ON",
                "-DCMAKE_PREFIX_PATH=" + str(relocated))
            run(cmake, "--build", str(consumer), "--parallel", "2")
            run(str(consumer / "v7_sdk_consumer"))
            run(str(consumer / "v7_sdk_cxx_consumer"))

    def test_native_start_and_scored_reader_bind_the_same_original_records(self):
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            self.skipTest("C compiler unavailable")
        source = ROOT / "research/english_kws_v7"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = root / "dump_scored"
            subprocess.run(
                [
                    compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-ffp-contract=off", "-fno-fast-math",
                    *(source / name for name in (
                        "v7_ctc.c", "v7_kws_stream.c", "v7_ctc_scored.c",
                        "v7_kws_scored.c", "v7_capture_epoch.c", "v7_capture_binding.c",
                        "v7_device_binding_scored.c", "v7_c11_dump_scored_logits.c",
                    )),
                    ROOT / "tools/sha256.c", "-lm", "-o", native,
                ],
                check=True,
                capture_output=True,
            )
            packs = {}
            pcm = root / "zero.pcm"
            pcm.write_bytes(bytes(32000))
            for word in score.WORDS:
                values = [0.0] * 54236
                values[43872] = .125 * score.CANDIDATES[word][1]
                values[43876:43876 + 257 * 40] = [.01] * (257 * 40)
                values[-40:] = [1.0] * 40
                pack = struct.pack("<8sII54236f", b"KWSV7C01", 1, len(values), *values)
                (root / (word + ".pack")).write_bytes(pack)
                packs[word] = digest(pack)
            plan, index, _ = scored_fixture(root, packs)
            for word, entry in index["runs"].items():
                binding = root / entry["binding"]["path"]
                logits = root / (word + ".logits")
                events = root / (word + ".events")
                result = subprocess.run(
                    [
                        native, binding, entry["loaded_binding_sha256"],
                        plan["setup"]["frontend_sha256"], plan["setup"]["firmware_sha256"],
                        root / (word + ".pack"), pcm, str(score.CANDIDATES[word][1]),
                        logits, events,
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(logits.stat().st_size, 97 * 4 * 4)
                # Still synthetic: the fixture room callbacks are not timestamps
                # from the native CLI or measurements from a real board.
                entry["startup_status"] = result.returncode
            report = score.score(
                root / "plan.json", index["plan_sha256"], root,
                save(root, "evidence.json", index)["sha256"],
            )
            self.assertEqual(report["origin"], "synthetic-test-fixture")
            self.assertEqual(report["candidate_replays"], 384)
            self.assertFalse(report["shipping_approved"])
            for word, entry in index["runs"].items():
                self.assertEqual(
                    report["candidates"][word]["binding_sha256"], entry["loaded_binding_sha256"]
                )

    def test_scored_refuses_legacy_candidate_and_nonfinite_resealed_records(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, index, traces = scored_fixture(root)
            path = root / "MERO.bin"
            good = path.read_bytes()
            legacy = score.RECORD.pack(
                b"KWV7BND1", score.CANDIDATES["MERO"][1], 200, 450, good[44:108],
                good[108:172], good[172:236],
            )
            wrong_id = struct.pack("<I", score.CANDIDATES["VOSEN"][1])
            variants = (
                (legacy, "scored G5 record length"),
                (good[:8] + wrong_id + good[12:], "record magic or candidate"),
                (good[:28] + struct.pack("<d", float("nan")) + good[36:], "nonfinite"),
                (good[:36] + struct.pack("<d", -0.01) + good[44:], "completion"),
                (good[:12] + struct.pack("<I", 2) + good[16:], "window or cooldown"),
                (good[:108] + b"5" * 64 + good[172:], "runtime tuple"),
            )
            for raw, error in variants:
                with self.subTest(error=error):
                    seal_binding(root, plan, index, traces, "MERO", raw)
                    index["plan_sha256"] = save(root, "plan.json", plan)["sha256"]
                    with self.assertRaisesRegex(ValueError, error):
                        score.score(root / "plan.json", index["plan_sha256"], root,
                                    save(root, "evidence.json", index)["sha256"])
            seal_binding(root, plan, index, traces, "MERO", good)
            index["plan_sha256"] = save(root, "plan.json", plan)["sha256"]
            index["schema"] = "ssc305-v7-callback-evidence-v1"
            with self.assertRaisesRegex(ValueError, "capture plan"):
                score.score(root / "plan.json", index["plan_sha256"], root,
                            save(root, "evidence.json", index)["sha256"])


if __name__ == "__main__":
    unittest.main()
