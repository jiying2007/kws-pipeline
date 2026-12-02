"""Synthetic clock and PCM fixtures only. No physical product or device is exercised."""

import copy
import hashlib
import itertools
import json
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
