#!/usr/bin/env python3
"""Tests for the iteration evaluation harness (plan week 1-2 foundation)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "plan"))
sys.path.insert(0, str(ROOT / "tests"))

import convert_negative57_events as conv57  # noqa: E402
import export_negative_events as expneg  # noqa: E402
import export_ctc_negative_events as ecne  # noqa: E402
import export_ctc_c_events as ecce  # noqa: E402
import joint_operating_point as jop  # noqa: E402
import long_far_stream as lfs  # noqa: E402
import iteration_report as ir  # noqa: E402
import manifest_check as mc  # noqa: E402
import negative_exposure_budget as neb  # noqa: E402
import negative57_far_curve as nfc  # noqa: E402
import positive_frr_curve as pfc  # noqa: E402
import retrain_isolation_gate as rig  # noqa: E402
import retrain_split_feasibility as rsf  # noqa: E402
import retrain_acceptance as rac  # noqa: E402
import sealed_far_gate as sfg  # noqa: E402
import sealed_source_admission as ssa  # noqa: E402
import training_label_source_preflight as tlsp  # noqa: E402
import run_sealed_far_chain as rsfc  # noqa: E402
import run_ctc_c_far_chain as rccfc  # noqa: E402
import run_retrain_chain as rrc  # noqa: E402
import asr_consensus_fixtures as acf  # noqa: E402
import training_env_check as tec  # noqa: E402
import training_data_audit as tda  # noqa: E402
import build_train_manifest as btm  # noqa: E402
import build_synthetic_train_manifest as bstm  # noqa: E402
import build_aishell_sealed_manifest as basm  # noqa: E402
import enrich_manifest_hashes as emh  # noqa: E402
import select_far_subset as sfs  # noqa: E402
import score_events as se  # noqa: E402
import sealed_gate as sg  # noqa: E402

PRE_MS = 150.0
POST_MS = 500.0


def make_fixture():
    """4 speakers: each has one positive recording (2 keywords) and 1h negative."""
    refs, base_dets, cand_dets = [], [], []
    for index, speaker in enumerate(("s1", "s2", "s3", "s4")):
        recording = f"pos-{speaker}"
        refs.append(
            {
                "recording": recording,
                "duration_s": 60.0,
                "speaker_id": speaker,
                "scenario": "near" if index < 2 else "far",
                "expected": [
                    {"keyword_id": 1, "start_s": 10.0, "end_s": 10.8},
                    {"keyword_id": 2, "start_s": 30.0, "end_s": 30.8},
                ],
            }
        )
        base_dets.append({"recording": recording, "keyword_id": 1,
                          "time_s": 11.0, "confidence": 0.9})
        cand_dets.append({"recording": recording, "keyword_id": 1,
                          "time_s": 11.0, "confidence": 0.9})
        if speaker != "s1":  # baseline misses keyword 2 for s1
            base_dets.append({"recording": recording, "keyword_id": 2,
                              "time_s": 31.0, "confidence": 0.9})
        cand_dets.append({"recording": recording, "keyword_id": 2,
                          "time_s": 31.0, "confidence": 0.9})
        negative = f"neg-{speaker}"
        refs.append({"recording": negative, "duration_s": 3600.0,
                     "speaker_id": speaker, "scenario": "near", "expected": []})
    return refs, base_dets, cand_dets


class ScoreTests(unittest.TestCase):
    def test_score_summary_and_bounds(self):
        refs, base_dets, _ = make_fixture()
        summary, _, _ = ir._evaluate(refs, base_dets, PRE_MS, POST_MS)
        self.assertEqual(summary["expected"], 8)
        self.assertEqual(summary["matched"], 7)
        self.assertEqual(summary["false_rejects"], 1)
        self.assertAlmostEqual(summary["frr"], 0.125)
        self.assertAlmostEqual(summary["worst_keyword_frr"], 0.25)
        self.assertEqual(summary["negative_recording_audio_hours"], 4.0)
        self.assertEqual(summary["negative_recording_false_accepts"], 0)
        # zero events over 4h -> -ln(0.05)/4 = 0.7489 /h
        self.assertAlmostEqual(
            summary["negative_recording_far_upper_95_per_hour"],
            -math.log(0.05) / 4.0, places=6,
        )
        self.assertGreater(summary["frr_upper95"], summary["frr"])
        self.assertIn("near", summary["slices"]["scenario"])
        self.assertEqual(summary["slices"]["scenario"]["far"]["expected"], 4)

    def test_wilson_upper(self):
        self.assertAlmostEqual(ir.wilson_upper(0, 0), 1.0)
        bound = ir.wilson_upper(0, 600)
        self.assertGreater(bound, 0.0)
        self.assertLess(bound, 0.006)
        self.assertGreater(ir.wilson_upper(6, 600), 0.01)

    def test_threshold_filter(self):
        refs, base_dets, _ = make_fixture()
        dets = list(base_dets) + [{"recording": "neg-s1", "keyword_id": 1,
                                   "time_s": 100.0, "confidence": 0.5}]
        low, _, _ = ir._evaluate(refs, dets, PRE_MS, POST_MS, threshold=0.4)
        high, _, _ = ir._evaluate(refs, dets, PRE_MS, POST_MS, threshold=0.8)
        self.assertEqual(low["negative_recording_false_accepts"], 1)
        self.assertEqual(high["negative_recording_false_accepts"], 0)


class CurveTests(unittest.TestCase):
    def test_curve_selects_operating_point(self):
        refs, base_dets, _ = make_fixture()
        # 4 x 8h negatives: enough exposure to bound FAR at 0.10/h.
        for row in refs:
            if row["recording"].startswith("neg-"):
                row["duration_s"] = 28800.0
        dets = list(base_dets) + [{"recording": "neg-s1", "keyword_id": 1,
                                   "time_s": 100.0, "confidence": 0.5}]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            ref_path = tmp / "refs.jsonl"
            det_path = tmp / "dets.jsonl"
            out_path = tmp / "curve.json"
            ref_path.write_text("\n".join(json.dumps(r) for r in refs) + "\n",
                                encoding="utf-8")
            det_path.write_text("\n".join(json.dumps(d) for d in dets) + "\n",
                                encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = ir.main(["curve", "--references", str(ref_path),
                                "--detections", str(det_path),
                                "--target-far", "0.1",
                                "--out", str(out_path)])
            self.assertEqual(code, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIsNotNone(report["selected"])
            self.assertLessEqual(report["selected"]["negative_far_per_hour"], 0.1)
            self.assertEqual(report["selected"]["threshold"], 0.9)
            self.assertEqual(report["status"], "OK")
            self.assertTrue(report["selected"]["exposure_ok"])

    def test_curve_rejects_operating_point_without_exposure(self):
        refs, base_dets, _ = make_fixture()  # only 4h negative exposure
        dets = list(base_dets) + [{"recording": "neg-s1", "keyword_id": 1,
                                   "time_s": 100.0, "confidence": 0.5}]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            ref_path = tmp / "refs.jsonl"
            det_path = tmp / "dets.jsonl"
            out_path = tmp / "curve.json"
            ref_path.write_text("\n".join(json.dumps(r) for r in refs) + "\n",
                                encoding="utf-8")
            det_path.write_text("\n".join(json.dumps(d) for d in dets) + "\n",
                                encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = ir.main(["curve", "--references", str(ref_path),
                                "--detections", str(det_path),
                                "--target-far", "0.1",
                                "--out", str(out_path)])
            self.assertEqual(code, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "INSUFFICIENT_EXPOSURE")
            self.assertIsNone(report["selected"])
            self.assertGreater(report["far_feasible_points"], 0)
            self.assertEqual(report["far_feasible_points"],
                             report["exposure_limited_points"])
            self.assertGreater(report["points"][0]["required_negative_hours"],
                               report["points"][0]["negative_hours"])


class CompareTests(unittest.TestCase):
    def test_compare_promotes_better_candidate(self):
        refs, base_dets, cand_dets = make_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            paths = {}
            for name, rows in (("refs", refs), ("base", base_dets), ("cand", cand_dets)):
                path = tmp / f"{name}.jsonl"
                path.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                encoding="utf-8")
                paths[name] = path
            out_path = tmp / "compare.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = ir.main(["compare", "--references", str(paths["refs"]),
                                "--baseline-detections", str(paths["base"]),
                                "--candidate-detections", str(paths["cand"]),
                                "--samples", "500", "--out", str(out_path)])
            self.assertEqual(code, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["verdict"], "PROMOTE")
            self.assertLess(report["difference_point"], 0.0)
            self.assertLess(report["difference_ci"][1], 0.01)

    def test_compare_identical_is_non_inferior(self):
        refs, base_dets, _ = make_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            paths = {}
            for name, rows in (("refs", refs), ("base", base_dets)):
                path = tmp / f"{name}.jsonl"
                path.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                encoding="utf-8")
                paths[name] = path
            out_path = tmp / "compare.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = ir.main(["compare", "--references", str(paths["refs"]),
                                "--baseline-detections", str(paths["base"]),
                                "--candidate-detections", str(paths["base"]),
                                "--samples", "300", "--out", str(out_path)])
            self.assertEqual(code, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["verdict"], "NON_INFERIOR")
            self.assertAlmostEqual(report["difference_point"], 0.0)

    def test_compare_far_mismatch_overrides_promote(self):
        refs, base_dets, cand_dets = make_fixture()
        cand_dets.append({"recording": "neg-s1", "keyword_id": 1,
                          "time_s": 100.0, "confidence": 0.9})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            paths = {}
            for name, rows in (("refs", refs), ("base", base_dets), ("cand", cand_dets)):
                path = tmp / f"{name}.jsonl"
                path.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                encoding="utf-8")
                paths[name] = path
            out_path = tmp / "compare.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = ir.main(["compare", "--references", str(paths["refs"]),
                                "--baseline-detections", str(paths["base"]),
                                "--candidate-detections", str(paths["cand"]),
                                "--samples", "300", "--out", str(out_path)])
            self.assertEqual(code, 2)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["verdict"], "REJECT")
            self.assertFalse(report["far_parity"]["ok"])
            self.assertGreater(report["far_parity"]["candidate_per_hour"],
                               report["far_parity"]["baseline_per_hour"])


class GateTests(unittest.TestCase):
    def _summary(self):
        return {
            "frr": 0.01, "frr_upper95": 0.015,
            "negative_recording_audio_hours": 32.0,
            "negative_recording_false_accepts": 0,
            "negative_recording_far_per_hour": 0.0,
            "negative_recording_far_upper_95_per_hour": 0.12,
            "p95_post_end_latency_ms": 200.0,
            "per_keyword": {
                "1": {"expected": 600, "false_rejects": 6, "frr": 0.01,
                      "frr_upper95": 0.015},
                "2": {"expected": 600, "false_rejects": 6, "frr": 0.01,
                      "frr_upper95": 0.015},
            },
        }

    def test_gates_pass(self):
        gates = ir.load_json(ir.DEFAULT_GATES)
        report = ir.evaluate_gates(
            self._summary(), gates,
            {"speakers": 40, "p99_inference_ms": 35.0, "cpu_pct": 3.5,
             "rss_mb": 70.0},
        )
        self.assertTrue(report["passed"], report["failed"])

    def test_gates_fail_on_frr_and_latency(self):
        gates = ir.load_json(ir.DEFAULT_GATES)
        summary = self._summary()
        summary["frr"] = 0.06
        summary["p95_post_end_latency_ms"] = 600.0
        report = ir.evaluate_gates(
            summary, gates,
            {"speakers": 40, "p99_inference_ms": 50.0, "cpu_pct": 5.0},
        )
        self.assertFalse(report["passed"])
        self.assertIn("overall_frr", report["failed"])
        self.assertIn("p95_word_end_latency_ms", report["failed"])
        self.assertIn("p99_inference_ms", report["failed"])
        self.assertIn("cpu_pct", report["failed"])

    def test_gate_config_exposure_floor_must_support_far(self):
        gates = ir.load_json(ir.DEFAULT_GATES)
        gates["qualification"]["min_negative_hours"] = 24.0
        report = ir.evaluate_gates(self._summary(), gates)
        self.assertFalse(report["passed"])
        self.assertIn("gate_config_negative_hours_budget", report["failed"])
        gates["qualification"]["min_negative_hours"] = 30.0
        self.assertTrue(ir.evaluate_gates(self._summary(), gates)["passed"])


class ManifestTests(unittest.TestCase):
    def _row(self, item_id, split, digest, speaker, source="src-a", room="room-1"):
        return {"id": item_id, "split": split, "pcm_sha256": digest,
                "speaker_id": speaker, "source_id": source, "room_id": room,
                "engine": "piper"}

    def test_clean_manifest(self):
        digest = "a" * 64
        rows = [self._row("t1", "train", digest, "s1"),
                self._row("d1", "dev", "b" * 64, "s2",
                          source="src-b", room="room-2")]
        report = mc.check_manifest(rows)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["engine_cross_split"])

    def test_speaker_leak_and_duplicate_pcm(self):
        rows = [self._row("t1", "train", "a" * 64, "s1"),
                self._row("d1", "dev", "a" * 64, "s1")]
        report = mc.check_manifest(rows)
        self.assertFalse(report["valid"])
        self.assertTrue(any(leak["field"] == "speaker_id"
                            for leak in report["group_leaks"]))
        self.assertEqual(len(report["pcm_duplicate_leaks"]), 1)


def make_joint_evidence(*, status="OK", viable=True, hours=31.0,
                        far=0.05, upper=0.08, frr=0.03):
    """Build a passing joint report + matching record claim."""
    point = {
        "threshold": 0.94, "false_accepts": 0, "far_per_hour": far,
        "far_upper_per_hour": upper, "degenerate": False,
        "worst_keyword_frr": frr, "joint_viable": viable,
    }
    model = {
        "status": status,
        "joint_viable_thresholds": [0.94] if viable and status == "OK" else [],
        "points": [point],
    }
    report = {
        "schema": "kws-joint-frr-far-v1", "negative_hours": hours,
        "target_far_per_hour": 0.10, "target_frr": 0.05,
        "models": {"old": model},
    }
    digest = ir.joint_report_digest(report)
    claim = {
        "report_sha256": digest, "viable_model_count": 1,
        "total_model_count": 1,
    }
    return report, claim


class RecordTests(unittest.TestCase):
    def test_template_is_valid(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        report = ir.validate_record(record)
        self.assertTrue(report["valid"], report["errors"])

    def test_promote_requires_metrics_and_sealed_evidence(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["decision"] = "promote"
        report = ir.validate_record(record)
        self.assertFalse(report["valid"])
        record["dev_syn"]["worst_keyword_frr"] = 0.02
        record["dev_syn"]["negative_far_per_hour"] = 0.0
        report = ir.validate_record(record)
        self.assertFalse(report["valid"])
        self.assertTrue(any("sealed_evaluation" in error
                             for error in report["errors"]), report["errors"])

    def test_promote_requires_consumed_sealed_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            manifest = tmp / "sealed.jsonl"
            final_report = tmp / "final.json"
            state_file = tmp / "state.json"
            manifest.write_text("sealed\n", encoding="utf-8")
            final_report.write_text("final\n", encoding="utf-8")
            record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
            record["decision"] = "promote"
            record["dev_syn"]["worst_keyword_frr"] = 0.02
            record["dev_syn"]["negative_far_per_hour"] = 0.0
            record["sealed_evaluation"] = {
                "manifest_sha256": sg.identity(manifest)["sha256"],
                "report_sha256": sg.identity(final_report)["sha256"],
                "commit": "deadbeef",
            }
            sg.init(manifest, "tester", state_file)
            armed = ir.validate_record(record, sg.load_state(state_file))
            self.assertFalse(armed["valid"])
            self.assertIn("sealed gate state is not CONSUMED", armed["errors"])

            joint_report, joint_claim = make_joint_evidence()
            record["joint_operating_point"] = joint_claim
            sg.consume(final_report, "deadbeef", state_file)
            consumed = ir.validate_record(record, sg.load_state(state_file),
                                          joint_report)
            self.assertTrue(consumed["valid"], consumed["errors"])

    def test_promote_requires_joint_evidence(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["decision"] = "promote"
        record["dev_syn"]["worst_keyword_frr"] = 0.02
        record["dev_syn"]["negative_far_per_hour"] = 0.0
        joint_report, joint_claim = make_joint_evidence()
        record["joint_operating_point"] = joint_claim
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            manifest = tmp / "sealed.jsonl"
            final_report = tmp / "final.json"
            state_file = tmp / "state.json"
            manifest.write_text("sealed\n", encoding="utf-8")
            final_report.write_text("final\n", encoding="utf-8")
            record["sealed_evaluation"] = {
                "manifest_sha256": sg.identity(manifest)["sha256"],
                "report_sha256": sg.identity(final_report)["sha256"],
                "commit": "deadbeef",
            }
            sg.init(manifest, "tester", state_file)
            sg.consume(final_report, "deadbeef", state_file)
            state = sg.load_state(state_file)
            no_report = ir.validate_record(record, state, None)
            self.assertFalse(no_report["valid"])
            self.assertTrue(any("joint" in e for e in no_report["errors"]))
            ok = ir.validate_record(record, state, joint_report)
            self.assertTrue(ok["valid"], ok["errors"])

    def test_promote_rejects_no_operating_point(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["decision"] = "promote"
        joint_report, joint_claim = make_joint_evidence(
            status="NO_OPERATING_POINT", viable=False)
        record["joint_operating_point"] = joint_claim
        errors = ir.validate_joint_report(joint_report, record, ir.load_json(ir.DEFAULT_GATES))
        self.assertTrue(any("status" in e for e in errors), errors)
        self.assertTrue(any("no viable" in e for e in errors), errors)

    def test_promote_rejects_insufficient_exposure(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["decision"] = "promote"
        joint_report, joint_claim = make_joint_evidence(hours=2.8)
        record["joint_operating_point"] = joint_claim
        errors = ir.validate_joint_report(joint_report, record, ir.load_json(ir.DEFAULT_GATES))
        self.assertTrue(any("exposure" in e for e in errors), errors)

    def test_promote_rejects_tampered_joint_digest(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["decision"] = "promote"
        joint_report, joint_claim = make_joint_evidence()
        joint_claim["report_sha256"] = "0" * 64
        record["joint_operating_point"] = joint_claim
        errors = ir.validate_joint_report(joint_report, record, ir.load_json(ir.DEFAULT_GATES))
        self.assertTrue(any("digest" in e for e in errors), errors)

    def test_promote_rejects_degenerate_and_over_gate_points(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["decision"] = "promote"
        joint_report, joint_claim = make_joint_evidence(
            far=0.50, upper=0.90, frr=0.40)
        record["joint_operating_point"] = joint_claim
        errors = ir.validate_joint_report(joint_report, record, ir.load_json(ir.DEFAULT_GATES))
        self.assertTrue(any("FAR gate" in e for e in errors), errors)
        self.assertTrue(any("FRR gate" in e for e in errors), errors)

    def test_bad_digest_rejected(self):
        record = ir.load_json(ir.DEFAULT_RECORD_TEMPLATE)
        record["config_sha256"] = "xyz"
        self.assertFalse(ir.validate_record(record)["valid"])


class NegativeExposureBudgetTests(unittest.TestCase):
    def test_stream_hours_does_not_divide_sample_count(self):
        # Gate57 negative-float.json: 15 streams, 161,688,053 int16 samples
        # at 16 kHz -> 2.8071 h (not 1.4035 h).
        self.assertAlmostEqual(se.stream_hours(161688053),
                               161688053 / 16000 / 3600, places=9)
        self.assertAlmostEqual(se.stream_hours(16000), 1.0 / 3600.0, places=9)

    def test_known_budgets(self):
        self.assertAlmostEqual(neb.required_hours(0, 0.1), 29.9573227355, places=6)
        self.assertAlmostEqual(neb.required_hours(1, 0.1), 47.4386451839, places=6)

    def test_budget_matches_scoring_bound(self):
        for count in (0, 1, 2):
            hours = neb.required_hours(count, 0.1)
            with self.subTest(count=count):
                self.assertLessEqual(
                    se.poisson_rate_upper_bound_per_hour(count, hours), 0.1 + 1e-9)
                self.assertGreater(
                    se.poisson_rate_upper_bound_per_hour(count, hours * 0.99), 0.1)

    def test_cli_json(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = neb.main(["--far", "0.1", "--false-alarms", "0", "1", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["schema"], neb.SCHEMA)
        self.assertEqual([row["false_alarms"] for row in report["exposure"]], [0, 1])


class SealedGateTests(unittest.TestCase):
    def _files(self, tmp):
        tmp = pathlib.Path(tmp)
        manifest = tmp / "sealed.jsonl"
        report = tmp / "final-report.json"
        state = tmp / "state.json"
        manifest.write_text('{"recording":"sealed-1","duration_s":1.0,'
                            '"expected":[]}\n', encoding="utf-8")
        report.write_text('{"passed":true}\n', encoding="utf-8")
        return manifest, report, state

    def test_lifecycle_is_one_shot(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, report, state = self._files(tmp)
            self.assertEqual(sg.check(state_path=state)["status"], "NOT_ARMED")
            sg.init(manifest, "tester", state)
            self.assertTrue(sg.check(manifest, state)["ok"])
            other = pathlib.Path(tmp) / "other.jsonl"
            other.write_text("different manifest\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                sg.init(other, "tester", state)
            sg.consume(report, "abc123", state)
            self.assertFalse(sg.check(manifest, state)["ok"])
            with self.assertRaises(ValueError):
                sg.consume(report, "abc123", state)
            saved = sg.load_state(state)
            self.assertEqual(saved["status"], "CONSUMED")
            self.assertEqual(saved["history"][0]["commit"], "abc123")

    def test_manifest_change_after_arming_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _, state = self._files(tmp)
            sg.init(manifest, "tester", state)
            manifest.write_text('{"recording":"sealed-2","duration_s":2.0,'
                                '"expected":[]}\n', encoding="utf-8")
            result = sg.check(manifest, state)
            self.assertFalse(result["ok"])
            self.assertIn("manifest digest differs", result["errors"][0])

    def test_cli_check_fails_when_not_armed(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = pathlib.Path(tmp) / "state.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = sg.main(["--state", str(state), "check"])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(stdout.getvalue())["ok"])


class Negative57ConversionTests(unittest.TestCase):
    """Independent holdout per-event -> harness, with gate57 replay cooldown."""

    def _event_data(self):
        # Two streams; stream A has one acoustic event split across 4 adjacent
        # frames (22514-22517) plus a distinct event at 16906.
        return {
            "schema": "kws-negative57-events-v1",
            "models": {"old": "a" * 64, "joint1212": "b" * 64},
            "streams": [
                {
                    "speaker": "0001", "samples": 16000 * 3600,
                    "clips": 10,
                    "events": {
                        "old": [[22514, 2, 0.6472], [22515, 2, 0.6478],
                                [22516, 2, 0.5936], [22517, 2, 0.5217],
                                [16906, 2, 0.5048]],
                        "joint1212": [[22514, 2, 0.6299], [22515, 2, 0.6290]],
                    },
                },
                {
                    "speaker": "0002", "samples": 16000 * 3600,
                    "clips": 8,
                    "events": {"old": [], "joint1212": []},
                },
            ],
        }

    def test_replay_cooldown_collapses_adjacent_frames(self):
        pairs = [[22514, 2, 0.6472], [22515, 2, 0.6478],
                 [22516, 2, 0.5936], [22517, 2, 0.5217],
                 [16906, 2, 0.5048]]
        kept = conv57.replay_events(pairs, (0.50, 0.70))
        # At word2 threshold 0.70 none exceed -> 0 detections.
        self.assertEqual(kept, [])
        kept = conv57.replay_events(pairs, (0.50, 0.50))
        # Adjacent frames collapse to one event (22514); 16906 is >30 frames
        # away so it is a second event. Raw candidates would give 5.
        self.assertEqual(len(kept), 2)
        self.assertEqual([d["frame"] for d in kept], [16906, 22514])
        self.assertAlmostEqual(kept[1]["time_s"], round(22514 * 0.02, 6))

    def test_threshold_060_yields_one_not_two_events(self):
        # Regression: memory once claimed "old has 2 events at 0.60" because
        # raw candidates 22514/22515 were counted separately. Cooldown makes
        # them one acoustic event, so the correct count is 1.
        pairs = [[22514, 2, 0.6472], [22515, 2, 0.6478],
                 [22516, 2, 0.5936], [22517, 2, 0.5217]]
        kept = conv57.replay_events(pairs, (0.60, 0.60))
        self.assertEqual(len(kept), 1)

    def test_convert_maps_negatives_only_and_exposure(self):
        data = self._event_data()
        refs, dets, meta = conv57.convert(
            data, "old", thresholds=(0.50, 0.70))
        self.assertEqual(len(refs), 2)
        self.assertTrue(all(r["expected"] == [] for r in refs))
        self.assertEqual(meta["deduplicated_detections"], 0)
        self.assertAlmostEqual(meta["exposure_hours"], 2.0, places=6)
        self.assertEqual(meta["raw_candidates"], 5)

    def test_curve_marks_insufficient_exposure(self):
        data = self._event_data()
        report = nfc.build_curve(
            data, target_far=0.10, confidence=0.95,
            thresholds=[(0.50, 0.50), (0.50, 0.70)])
        self.assertAlmostEqual(report["exposure_hours"], 2.0, places=6)
        for model, node in report["models"].items():
            self.assertEqual(node["status"], "INSUFFICIENT_EXPOSURE")
            for point in node["points"]:
                self.assertFalse(point["exposure_ok"])

    def test_curve_rejects_degenerate_above_max_score_point(self):
        # A threshold above every observed confidence yields 0 FAs only because
        # nothing can cross it. It must be flagged degenerate and must not make
        # status OK, even with enough exposure.
        data = self._event_data()
        # inflate exposure so a non-degenerate 0-FA point could be viable
        for s in data["streams"]:
            s["samples"] = 16000 * 3600 * 31  # 31h per stream -> 62h total
        report = nfc.build_curve(
            data, target_far=0.10, confidence=0.95,
            thresholds=[(0.70, 0.70), (1.0, 1.0)])
        for model, node in report["models"].items():
            p70, p100 = node["points"]
            # max observed score is < 0.65, so both 0.70 and 1.0 are degenerate
            self.assertTrue(p70["degenerate"])
            self.assertTrue(p100["degenerate"])
            self.assertEqual(p100["false_accepts"], 0)
            self.assertEqual(node["degenerate_feasible_points"], 2)
            # both 0-FA points are degenerate but exposure_ok -> not viable
            self.assertEqual(node["exposure_limited_points"], 0)
            self.assertEqual(node["status"], "NO_OPERATING_POINT")

    def test_curve_far_uses_single_implementation(self):
        data = self._event_data()
        report = nfc.build_curve(
            data, target_far=0.10, confidence=0.95,
            thresholds=[(0.50, 0.50)])
        self.assertEqual(report["single_implementation"], "eval/score_events.py")
        point = report["models"]["old"]["points"][0]
        expected_upper = se.poisson_rate_upper_bound_per_hour(
            point["false_accepts"], 2.0, confidence=0.95)
        self.assertAlmostEqual(point["negative_far_upper95_per_hour"],
                               expected_upper, places=9)


class SupplyConsumptionProofTests(unittest.TestCase):
    """Supply/consumption proof (audio-pipeline review H-1 follow-up).

    long_far_stream used to trust the scheduler's injected_samples for
    exposure. A runner that silently truncates stdin (text-mode 0x1A, a
    swallowed read error, a broken pipe) inflated the apparent FAR exposure.
    The harness now requires the runner to report engine-side
    processed_samples and rejects supply != consumption.
    """

    def test_honest_runner_verified(self):
        processed, mismatch = lfs.verify_supply_consumption(
            2 * 16000, [{"type": "stats", "processed_samples": 2 * 16000}]
        )
        self.assertEqual(processed, 2 * 16000)
        self.assertIsNone(mismatch)

    def test_truncating_runner_rejected(self):
        with self.assertRaises(RuntimeError) as ctx:
            lfs.verify_supply_consumption(
                2 * 16000, [{"type": "stats", "processed_samples": 16000}]
            )
        self.assertIn("supply/consumption mismatch", str(ctx.exception))
        self.assertIn("truncated", str(ctx.exception))

    def test_truncating_runner_allow_flag_reports_mismatch(self):
        processed, mismatch = lfs.verify_supply_consumption(
            2 * 16000, [{"type": "stats", "processed_samples": 16000}],
            allow_unverified=True,
        )
        self.assertEqual(processed, 16000)
        self.assertEqual(mismatch, 16000)

    def test_no_stats_runner_rejected_by_default(self):
        with self.assertRaises(RuntimeError) as ctx:
            lfs.verify_supply_consumption(2 * 16000, [])
        self.assertIn("no consumption stats", str(ctx.exception))

    def test_no_stats_runner_allowed_with_opt_in(self):
        processed, mismatch = lfs.verify_supply_consumption(
            2 * 16000, [], allow_unverified=True
        )
        self.assertIsNone(processed)
        self.assertIsNone(mismatch)

    def test_multiple_stats_records_rejected(self):
        with self.assertRaises(RuntimeError) as ctx:
            lfs.verify_supply_consumption(
                2 * 16000,
                [{"processed_samples": 32000}, {"processed_samples": 32000}],
            )
        self.assertIn("2 stats records", str(ctx.exception))

    def test_invalid_processed_samples_rejected(self):
        for value in (True, -1, 1.5, "32000", None):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                lfs.verify_supply_consumption(
                    2 * 16000, [{"processed_samples": value}]
                )

    def test_drain_events_separates_stats_from_detections(self):
        events = __import__("queue").Queue()
        events.put(("detection", '{"keyword_id":2,"time_s":1.0,"confidence":0.9}'))
        events.put(("detection", '{"type":"stats","processed_samples":32000}'))
        events.put(("eof", ""))
        detections: list[dict] = []
        consumption: list[dict] = []
        lfs.drain_events(events, detections, consumption)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["keyword_id"], 2)
        self.assertEqual(len(consumption), 1)
        self.assertEqual(consumption[0]["processed_samples"], 32000)


class GenericNegativeExportTests(unittest.TestCase):
    """Pure-function checks for the corpus-agnostic negative exporter."""

    def _wav(self, path: pathlib.Path, n_frames: int) -> None:
        import wave
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * n_frames)

    def test_manifest_groups_by_speaker_sorted(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            manifest = root / "m.jsonl"
            rows = [
                {"speaker_id": "s1", "path": "b.wav", "expected": []},
                {"speaker_id": "s2", "path": "c.wav"},
                {"speaker_id": "s1", "path": "a.wav", "expected": []},
            ]
            manifest.write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            groups = expneg.load_manifest(manifest)
            self.assertEqual(set(groups), {"s1", "s2"})
            self.assertEqual([p.as_posix() for p in groups["s1"]], ["a.wav", "b.wav"])

    def test_manifest_rejects_labelled_negative(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = pathlib.Path(td) / "m.jsonl"
            manifest.write_text(
                json.dumps({"speaker_id": "s1", "path": "a.wav",
                            "expected": [{"keyword_id": 1}]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                expneg.load_manifest(manifest)

    def test_read_pcm16_format_check(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "a.wav"
            self._wav(p, 16000)
            raw = expneg.read_pcm16(p)
            self.assertEqual(len(raw), 32000)
            # wrong sample rate
            import wave
            with wave.open(str(p), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(b"\x00\x00" * 100)
            with self.assertRaises(ValueError):
                expneg.read_pcm16(p)

    def test_model_paths_schema_compatible(self):
        old = pathlib.Path("/root/old/word31.onnx")
        paths = expneg.model_paths(pathlib.Path("/root/models"), old_model=old)
        self.assertEqual(set(paths), {"old", "joint1212", "joint2346",
                                      "margin1212", "margin2346"})
        self.assertEqual(paths["old"], old)
        self.assertEqual(paths["joint1212"],
                         pathlib.Path("/root/models/joint1212/word31.onnx"))
        self.assertEqual(expneg.SCHEMA, "kws-negative57-events-v1")


class JointOperatingPointTests(unittest.TestCase):
    """FRR/FAR threshold-axis alignment (no joint viable point => no promote)."""

    def test_frr_at_threshold_and_above_max(self):
        rows = [(0.60, 0.10), (0.70, 0.30), (0.90, 0.80)]
        self.assertAlmostEqual(jop.frr_at(rows, 0.90, 0.65), 0.10)
        self.assertAlmostEqual(jop.frr_at(rows, 0.90, 0.85), 0.30)
        self.assertAlmostEqual(jop.frr_at(rows, 0.90, 0.95), 1.0)

    def test_no_joint_point_when_scores_do_not_overlap(self):
        # positives max out at 0.70 (FRR already 90% there); negatives need
        # threshold 0.95 for FAR<=0.10. FRR at 0.95 = 1.0 -> no joint point.
        events = {
            "schema": "kws-negative57-events-v1",
            "models": {"old": "a" * 64},
            "streams": [{
                "speaker": "s1", "samples": 16000 * 3600 * 31, "clips": 5,
                "events": {"old": [[10, 2, 0.90], [20, 2, 0.85]]},
            }],
        }
        positive = {"points": [
            {"threshold": None, "worst_keyword_frr": 0.10},
            {"threshold": 0.60, "worst_keyword_frr": 0.10},
            {"threshold": 0.70, "worst_keyword_frr": 0.90},
        ]}
        report = jop.analyze(events, positive, target_far=0.10,
                             target_frr=0.05, confidence=0.95,
                             grid=(0.70, 0.90, 0.95))
        node = report["models"]["old"]
        self.assertEqual(node["status"], "NO_OPERATING_POINT")
        self.assertEqual(node["joint_viable_thresholds"], [])
        # 0.95 exceeds max negative score 0.90 -> degenerate
        p95 = [p for p in node["points"] if p["threshold"] == 0.95][0]
        self.assertTrue(p95["degenerate"])
        self.assertAlmostEqual(p95["worst_keyword_frr"], 1.0)


class PositiveFrrCurveTests(unittest.TestCase):
    """Paired positive FRR uses the same replay axis as negative FAR."""

    def test_two_frame_peak_counts_as_hit(self):
        # Candidates come in two-frame runs; replay keeps the min and maps
        # block = i//2. A 2-frame run at frames 10/11 -> time 0.20s.
        events = {
            "schema": "kws-positive-events-v1",
            "models": {"old": "a" * 64},
            "frame_seconds": 0.02,
            "suites": [{"suite": "repeat", "slots": [{
                "recording": "r0", "duration_s": 2.0,
                "expected": [{"keyword_id": 2, "start_s": 0.0, "end_s": 2.0}],
                "events": {"old": [[10, 2, 0.95], [11, 2, 0.95]]},
            }]}],
        }
        curve = pfc.frr_curve(events, grid=(0.90, 0.94))
        rows = {p["threshold"]: p["worst_keyword_frr"] for p in curve["points"]}
        self.assertAlmostEqual(rows[0.90], 0.0)
        self.assertAlmostEqual(rows[0.94], 0.0)
        # confidence 0.95 must miss a 0.96 threshold.
        curve96 = pfc.frr_curve(events, grid=(0.96,))
        self.assertAlmostEqual(curve96["points"][0]["worst_keyword_frr"], 1.0)

    def test_wrong_keyword_and_below_threshold_are_misses(self):
        events = {
            "schema": "kws-positive-events-v1",
            "models": {"old": "a" * 64},
            "frame_seconds": 0.02,
            "suites": [{"suite": "repeat", "slots": [{
                "recording": "r0", "duration_s": 2.0,
                "expected": [{"keyword_id": 2, "start_s": 0.0, "end_s": 2.0}],
                "events": {"old": [[10, 1, 0.99], [11, 1, 0.99]]},
            }]}],
        }
        curve = pfc.frr_curve(events, grid=(0.90,))
        self.assertAlmostEqual(curve["points"][0]["worst_keyword_frr"], 1.0)

    def test_worst_keyword_across_models(self):
        events = {
            "schema": "kws-positive-events-v1",
            "models": {"a": "a" * 64, "b": "b" * 64},
            "frame_seconds": 0.02,
            "suites": [{"suite": "repeat", "slots": [{
                "recording": "r0", "duration_s": 2.0,
                "expected": [{"keyword_id": 1, "start_s": 0.0, "end_s": 2.0}],
                "events": {
                    "a": [[10, 1, 0.95], [11, 1, 0.95]],
                    "b": [],
                },
            }]}],
        }
        curve = pfc.frr_curve(events, grid=(0.90,))
        # worst-keyword FRR takes the max across models: model b misses -> 1.0.
        self.assertAlmostEqual(curve["points"][0]["worst_keyword_frr"], 1.0)


class RetrainIsolationGateTests(unittest.TestCase):
    """Cross-manifest isolation: speaker-level, not filename-level."""

    def test_disjoint_speakers_pass(self):
        train = [{"id": "a0", "speaker_id": "S1", "pcm_sha256": "a" * 64}]
        sealed = [{"id": "b0", "speaker_id": "S2", "pcm_sha256": "b" * 64}]
        report = rig.check(train, sealed)
        self.assertTrue(report["valid"], report["errors"])

    def test_speaker_overlap_rejected_even_with_distinct_hashes(self):
        # Lesson from HI-MIA: hashed filenames + distinct PCM hashes still leak
        # when speaker_id is shared. The gate must catch this.
        train = [{"id": "h1", "speaker_id": "S1", "pcm_sha256": "a" * 64}]
        sealed = [{"id": "h2", "speaker_id": "S1", "pcm_sha256": "b" * 64}]
        report = rig.check(train, sealed)
        self.assertFalse(report["valid"])
        self.assertTrue(any("speaker_id overlaps" in e for e in report["errors"]))
        self.assertIn("S1", report["overlaps"]["speaker_id"])

    def test_pcm_hash_overlap_rejected(self):
        train = [{"id": "h1", "speaker_id": "S1", "pcm_sha256": "a" * 64}]
        sealed = [{"id": "h2", "speaker_id": "S2", "pcm_sha256": "a" * 64}]
        report = rig.check(train, sealed)
        self.assertFalse(report["valid"])
        self.assertEqual(report["pcm_hash_overlap_count"], 1)

    def test_missing_speaker_label_rejected(self):
        train = [{"id": "h1", "pcm_sha256": "a" * 64}]
        sealed = [{"id": "h2", "speaker_id": "S2", "pcm_sha256": "b" * 64}]
        report = rig.check(train, sealed)
        self.assertFalse(report["valid"])
        self.assertTrue(any("without speaker_id" in e for e in report["errors"]))

    def test_room_source_overlap_rejected(self):
        train = [{"id": "h1", "speaker_id": "S1", "room_id": "R1",
                  "pcm_sha256": "a" * 64}]
        sealed = [{"id": "h2", "speaker_id": "S2", "room_id": "R1",
                   "pcm_sha256": "b" * 64}]
        report = rig.check(train, sealed)
        self.assertFalse(report["valid"])
        self.assertTrue(any("room_id overlaps" in e for e in report["errors"]))


class RetrainSplitFeasibilityTests(unittest.TestCase):
    def test_speaker_count_is_not_exposure(self):
        # THCHS-like skew: 15 speakers but far under 30h. The core trap:
        # "45/15 split" sounds fine by count but fails by hours.
        hours = {f"S{i}": 0.5 for i in range(45)}
        hours.update({f"T{i}": 0.3 for i in range(15)})
        sealed = [f"T{i}" for i in range(15)]  # 15 speakers, 4.5h
        report = rsf.evaluate(hours, sealed, 30.0, 5.0, 30)
        self.assertFalse(report["valid"])
        self.assertFalse(report["sealed"]["hours_ok"])
        self.assertTrue(any("sealed exposure" in e for e in report["errors"]))

    def test_feasible_split_passes(self):
        hours = {f"S{i}": 0.7 for i in range(50)}
        hours.update({f"T{i}": 0.7 for i in range(10)})  # 10 speakers, 7h
        sealed = [f"T{i}" for i in range(10)]
        report = rsf.evaluate(hours, sealed, 5.0, 5.0, 5)
        self.assertTrue(report["valid"], report["errors"])

    def test_train_floor_enforced(self):
        hours = {f"S{i}": 1.0 for i in range(60)}
        sealed = [f"S{i}" for i in range(50)]  # 50h sealed, 10h train, 10 spk
        report = rsf.evaluate(hours, sealed, 30.0, 5.0, 30)  # need 30 train spk
        self.assertFalse(report["valid"])
        self.assertFalse(report["train"]["speakers_ok"])

    def test_unknown_sealed_speaker_rejected(self):
        hours = {"S1": 1.0, "S2": 1.0}
        report = rsf.evaluate(hours, ["S1", "GHOST"], 1.0, 0.5, 1)
        self.assertFalse(report["valid"])
        self.assertTrue(any("absent from speaker-hours" in e
                            for e in report["errors"]))

    def test_solve_reports_speakers_needed_by_hours(self):
        # Sorted by duration: 3 speakers of 1.0h reach 3.0h; tiny speakers first
        # would mislead, so greedy must take the largest.
        hours = {"A": 1.0, "B": 1.0, "C": 1.0, "d": 0.01, "e": 0.01}
        sol = rsf.min_speakers_for_hours(hours, 3.0)
        self.assertEqual(sol["speakers_needed"], 3)
        self.assertTrue(sol["reached"])
        self.assertEqual(sol["chosen_speakers"], ["A", "B", "C"])


def make_sealed_far_curve(*, hours=35.0, false_accepts=0, target_far=0.10,
                          model="m", degenerate=False):
    """Build a genuine curve via the authoritative gate (no forged status)."""
    samples = int(round(hours * 16000 * 3600))
    # [frame, word, confidence], spaced beyond replay cooldown so each
    # candidate is an independent detection.
    events = [[i * 1000, (i % 2) + 1, 0.9] for i in range(false_accepts)]
    if degenerate:
        events = [[0, 1, 0.9]]  # threshold 1.0 > max observed score 0.9
    data = {
        "streams": [{"samples": samples, "clips": 100,
                     "events": {model: events}}],
        "models": {model: "a" * 64},
    }
    threshold = 1.0 if degenerate else 0.70
    return nfc.build_curve(data, target_far=target_far, confidence=0.95,
                           thresholds=[(threshold, threshold)])


class SealedFarGateTests(unittest.TestCase):
    """Sealed FAR curve must have a non-degenerate viable point at gate FAR."""

    def _gates(self):
        return ir.load_json(ir.DEFAULT_GATES)

    def test_clean_curve_passes(self):
        curve = make_sealed_far_curve()
        rep = sfg.check(curve, self._gates())
        self.assertTrue(rep["valid"], rep["errors"])
        self.assertEqual(rep["models_checked"], ["m"])

    def test_missing_curve_fails_and_says_so(self):
        rep = sfg.check(None, self._gates())
        self.assertFalse(rep["valid"])
        self.assertTrue(any("sealed far report missing" in e
                            for e in rep["errors"]))

    def test_high_far_blocks(self):
        # 200 false accepts / 35h = 5.71/h >> 0.10/h
        curve = make_sealed_far_curve(false_accepts=200)
        rep = sfg.check(curve, self._gates())
        self.assertFalse(rep["valid"])
        self.assertTrue(any("status='NO_OPERATING_POINT'" in e
                            for e in rep["errors"]))

    def test_insufficient_exposure_blocks(self):
        # 0 FA needs 29.96h for FAR=0.10/h @95%; 10h is not enough.
        curve = make_sealed_far_curve(hours=10.0)
        rep = sfg.check(curve, self._gates())
        self.assertFalse(rep["valid"])
        self.assertTrue(any("status='INSUFFICIENT_EXPOSURE'" in e
                            for e in rep["errors"]))

    def test_forged_ok_status_with_degenerate_points_blocked(self):
        curve = make_sealed_far_curve(degenerate=True)
        curve["models"]["m"]["status"] = "OK"  # forged
        rep = sfg.check(curve, self._gates())
        self.assertFalse(rep["valid"])
        self.assertTrue(any("no viable point" in e for e in rep["errors"]))


class RetrainAcceptanceTests(unittest.TestCase):
    """All four data-side gates must pass; a missing report is a FAIL."""

    def _passing(self):
        gates = ir.load_json(ir.DEFAULT_GATES)
        joint, claim = make_joint_evidence()
        record = {"joint_operating_point": claim}
        iso = rig.check(
            [{"id": "t", "speaker_id": "S1", "pcm_sha256": "a" * 64}],
            [{"id": "s", "speaker_id": "S2", "pcm_sha256": "b" * 64}],
        )
        split = rsf.evaluate(
            {"S1": 35.0, "S2": 35.0}, ["S2"], 30.0, 5.0, 1)
        curve = make_sealed_far_curve()
        self.assertTrue(iso["valid"], iso["errors"])
        self.assertTrue(split["valid"], split["errors"])
        self.assertTrue(sfg.check(curve, gates)["valid"])
        return joint, iso, split, record, gates, curve

    def test_all_pass(self):
        joint, iso, split, record, gates, curve = self._passing()
        report = rac.check(joint, iso, split, record, gates, curve)
        self.assertTrue(report["valid"], report["errors"])
        self.assertTrue(report["all_checks_ran"])

    def test_missing_report_fails_and_says_so(self):
        joint, iso, split, record, gates, curve = self._passing()
        report = rac.check(joint, None, split, record, gates, curve)
        self.assertFalse(report["valid"])
        self.assertTrue(any("isolation report missing" in e
                            for e in report["errors"]))
        self.assertFalse(report["all_checks_ran"])

    def test_missing_sealed_far_blocks_acceptance(self):
        joint, iso, split, record, gates, curve = self._passing()
        report = rac.check(joint, iso, split, record, gates, None)
        self.assertFalse(report["valid"])
        self.assertTrue(any("sealed far report missing" in e
                            for e in report["errors"]))
        self.assertFalse(report["all_checks_ran"])

    def test_no_joint_point_blocks_acceptance(self):
        joint, iso, split, record, gates, curve = self._passing()
        no_point, claim = make_joint_evidence(status="NO_OPERATING_POINT",
                                              viable=False)
        rec = {"joint_operating_point": claim}
        report = rac.check(no_point, iso, split, rec, gates, curve)
        self.assertFalse(report["valid"])
        self.assertTrue(any("no viable operating point" in e
                            for e in report["errors"]))

    def test_leaked_isolation_blocks_acceptance(self):
        joint, _, split, record, gates, curve = self._passing()
        iso = rig.check(
            [{"id": "t", "speaker_id": "S1", "pcm_sha256": "a" * 64}],
            [{"id": "s", "speaker_id": "S1", "pcm_sha256": "b" * 64}],
        )
        self.assertFalse(iso["valid"])
        report = rac.check(joint, iso, split, record, gates, curve)
        self.assertFalse(report["valid"])
        self.assertTrue(any("isolation gate did not pass" in e
                            for e in report["errors"]))

    def test_sealed_far_no_operating_point_blocks_acceptance(self):
        joint, iso, split, record, gates, _ = self._passing()
        bad_curve = make_sealed_far_curve(false_accepts=200)
        report = rac.check(joint, iso, split, record, gates, bad_curve)
        self.assertFalse(report["valid"])
        self.assertTrue(any("sealed FAR model" in e for e in report["errors"]))

    def _candidate_evidence(self, name="ctc_c_runtime"):
        joint, iso, split, record, gates, _ = self._passing()
        joint["models"] = {name: joint["models"]["old"]}
        record = {"joint_operating_point": {
            "report_sha256": ir.joint_report_digest(joint),
            "viable_model_count": 1, "total_model_count": 1}}
        curve = make_sealed_far_curve(model=name)
        return joint, iso, split, record, gates, curve

    def test_model_binding_accepts_matching_candidate(self):
        joint, iso, split, record, gates, curve = self._candidate_evidence()
        report = rac.check(joint, iso, split, record, gates, curve,
                           expected_model="ctc_c_runtime",
                           expected_model_sha256="a" * 64)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["model_binding"]["expected_model"], "ctc_c_runtime")

    def test_model_binding_rejects_stale_joint_report(self):
        joint, iso, split, record, gates, curve = self._candidate_evidence()
        report = rac.check(joint, iso, split, record, gates, curve,
                           expected_model="word31-gate57")
        self.assertFalse(report["valid"])
        self.assertTrue(any("joint report has no model" in e for e in report["errors"]))
        self.assertTrue(any("sealed far report has no model" in e for e in report["errors"]))

    def test_model_binding_rejects_wrong_model_sha(self):
        joint, iso, split, record, gates, curve = self._candidate_evidence()
        report = rac.check(joint, iso, split, record, gates, curve,
                           expected_model="ctc_c_runtime",
                           expected_model_sha256="b" * 64)
        self.assertFalse(report["valid"])
        self.assertTrue(any("does not bind candidate model" in e for e in report["errors"]))


class SealedSourceAdmissionTests(unittest.TestCase):
    """External sealed source must be license-clean, long, independent."""

    def _gates(self):
        return ir.load_json(ir.DEFAULT_GATES)

    def test_aishell_apache2_passes(self):
        cand = {"name": "aishell-1", "license": "Apache-2.0", "hours": 178,
                "speakers": 400, "sample_rate_hz": 16000,
                "source_id": "SLR33", "independent_of_training": True}
        rep = ssa.evaluate(cand, self._gates())
        self.assertTrue(rep["valid"], rep["errors"])

    def test_stcmds_nc_license_rejected(self):
        # Real case: ST-CMDS is CC BY-NC-ND 4.0 -> cannot back a KWS product.
        cand = {"name": "stcmds", "license": "CC BY-NC-ND 4.0", "hours": 102,
                "speakers": 855, "sample_rate_hz": 16000,
                "source_id": "SLR38", "independent_of_training": True}
        rep = ssa.evaluate(cand, self._gates())
        self.assertFalse(rep["valid"])
        self.assertFalse(rep["checks"]["license"])
        self.assertTrue(any("disallows product use" in e
                            for e in rep["errors"]))

    def test_training_source_cannot_self_certify(self):
        cand = {"name": "thchs30", "license": "Apache-2.0", "hours": 34,
                "speakers": 60, "sample_rate_hz": 16000,
                "source_id": "SLR18", "independent_of_training": False}
        rep = ssa.evaluate(cand, self._gates())
        self.assertFalse(rep["valid"])
        self.assertFalse(rep["checks"]["independent"])

    def test_short_or_wrong_rate_rejected(self):
        base = {"name": "x", "license": "CC-BY-4.0", "hours": 40,
                "speakers": 100, "sample_rate_hz": 16000,
                "source_id": "X1", "independent_of_training": True}
        short = dict(base, hours=10)
        self.assertFalse(ssa.evaluate(short, self._gates())["checks"]["hours"])
        wrong_rate = dict(base, sample_rate_hz=8000)
        self.assertFalse(ssa.evaluate(wrong_rate,
                                      self._gates())["checks"]["sample_rate"])


class TrainingEnvCheckTests(unittest.TestCase):
    """Trainer is CPU-only; readiness is torch+import+assets, not GPU."""

    def test_version_parse(self):
        self.assertEqual(tec._parse_version("2.4.1+cpu"), (2, 4, 1))
        self.assertEqual(tec._parse_version("1.13.0"), (1, 13, 0))
        self.assertEqual(tec._parse_version("abc"), ())

    def test_missing_assets_fail(self):
        # torch/trainer may or may not be installed; assets check is independent
        # and must fail clearly when files are absent.
        report = tec.check(pathlib.Path("/nonexistent/tokens"),
                           pathlib.Path("/nonexistent/keywords"),
                           [pathlib.Path("/nonexistent/manifest.jsonl")])
        self.assertFalse(report["valid"])
        self.assertFalse(report["checks"]["tokens"])
        self.assertFalse(report["checks"]["manifest"])
        self.assertTrue(any("tokens missing" in e for e in report["errors"]))

    def test_cuda_never_gating(self):
        # The verdict must never include a CUDA requirement.
        report = tec.check(None, None, [])
        self.assertFalse(report["info"]["cuda_is_gating"])
        self.assertIn("cuda_is_gating", report["info"])


class TrainingDataAuditTests(unittest.TestCase):
    """Label-based research manifests are not CTC-trainable (no keyword id)."""

    def test_label_manifest_not_trainable(self):
        rows = [{"kind": "development", "label": 1, "wav": "a.wav"},
                {"kind": "development", "label": 0, "wav": "b.wav"}]
        rep = tda.audit(rows, None)
        self.assertEqual(rep["verdict"], "NO_TARGETS")
        self.assertFalse(rep["trainable"])
        self.assertEqual(rep["counts"]["label_based"], 2)

    def test_targets_but_no_audio(self):
        rows = [{"audio": "/no/such.wav", "target_ids": [1, 2, 3, 4],
                 "speaker_id": "s1"}]
        rep = tda.audit(rows, None)
        self.assertEqual(rep["verdict"], "NO_AUDIO")
        self.assertFalse(rep["trainable"])

    def test_ready_with_real_audio(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            wav = pathlib.Path(d) / "a.wav"
            wav.write_bytes(b"\x00" * 16)
            rows = [{"audio": str(wav), "target_ids": [1, 2, 3, 4],
                     "speaker_id": "s1"}]
            rep = tda.audit(rows, pathlib.Path(d))
            self.assertEqual(rep["verdict"], "READY")
            self.assertTrue(rep["trainable"])

    def test_empty_manifest(self):
        rep = tda.audit([], None)
        self.assertEqual(rep["verdict"], "EMPTY")


class BuildTrainManifestTests(unittest.TestCase):
    """keyword-labeled manifest -> train_ctc rows with target_ids."""

    def test_keyword_to_target_ids(self):
        import tempfile
        token_map = {"ni3": 1, "hao3": 2, "xiao3": 3, "wo1": 4}
        with tempfile.TemporaryDirectory() as d:
            wav = pathlib.Path(d) / "a.wav"
            wav.write_bytes(b"\x00" * 16)
            rows = [{"keyword_id": 1, "path": "a.wav", "speaker_id": "s1"}]
            rep = btm.build(rows, [pathlib.Path(d)], token_map,
                            btm.DEFAULT_KEYWORD_TOKENS)
            self.assertTrue(rep["valid"], rep["errors"])
            self.assertEqual(rep["rows"], 1)
            self.assertEqual(rep["manifests"][0]["target_ids"], [1, 2, 3, 4])
            self.assertEqual(rep["manifests"][0]["speaker_id"], "s1")

    def test_unknown_keyword_rejected(self):
        rep = btm.build([{"keyword_id": 9, "path": "x.wav"}], [], {},
                        btm.DEFAULT_KEYWORD_TOKENS)
        self.assertFalse(rep["valid"])
        self.assertTrue(any("unknown keyword_id" in e for e in rep["errors"]))
        self.assertEqual(rep["rejected"], 1)

    def test_missing_audio_rejected_not_skipped(self):
        rep = btm.build([{"keyword_id": 1, "path": "no.wav"}], [],
                        {"ni3": 1, "hao3": 2, "xiao3": 3, "wo1": 4},
                        btm.DEFAULT_KEYWORD_TOKENS)
        self.assertFalse(rep["valid"])
        self.assertTrue(any("audio not found" in e for e in rep["errors"]))

    def test_keyword_tsv_parse(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            tsv = pathlib.Path(d) / "kw.tsv"
            tsv.write_text("# id\ttext\tth\tpinyin\n1\t你好小窝\t0.55\tni3 hao3 xiao3 wo1\n")
            kw = btm.keyword_tokens_from_tsv(tsv)
            self.assertEqual(kw[1], ["ni3", "hao3", "xiao3", "wo1"])


class SyntheticTrainManifestTest(unittest.TestCase):
    def setUp(self):
        self.token_map = {"ni3": 1, "hao3": 2, "xiao3": 3, "wo1": 4}

    def test_preserves_hard_negative_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            wav = pathlib.Path(d) / "a.wav"
            wav.write_bytes(b"\x00" * 16)
            rows = [{
                "split": "train", "kind": "confusable", "family_id": "train-confusable-1",
                "variant": 0, "keyword_id": None,
                "tokens": ["ni3", "hao3", "wo1"], "target_ids": [1, 2, 4],
                "path": "a.wav",
            }]
            rep = bstm.build(rows, self.token_map, split="train",
                             index_dir=pathlib.Path(d))
            self.assertTrue(rep["valid"], rep["errors"])
            self.assertEqual(rep["rows"], 1)
            item = rep["manifests"][0]
            self.assertEqual(item["target_ids"], [1, 2, 4])
            self.assertEqual(item["kind"], "confusable")
            self.assertEqual(item["source_id"], "synthetic:train-confusable-1")

    def test_target_token_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            wav = pathlib.Path(d) / "a.wav"
            wav.write_bytes(b"\x00" * 16)
            rows = [{
                "split": "train", "kind": "positive", "family_id": "p",
                "tokens": ["ni3", "hao3"], "target_ids": [1, 9], "path": "a.wav",
            }]
            rep = bstm.build(rows, self.token_map, split="train",
                             index_dir=pathlib.Path(d))
            self.assertFalse(rep["valid"])
            self.assertTrue(any("target_ids differ" in e for e in rep["errors"]))

    def test_split_filter_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            wav = pathlib.Path(d) / "a.wav"
            wav.write_bytes(b"\x00" * 16)
            base = {"kind": "positive", "family_id": "p", "tokens": ["ni3"],
                    "target_ids": [1], "path": "a.wav"}
            rows = [{**base, "split": "train", "variant": 0},
                    {**base, "split": "train", "variant": 1},
                    {**base, "split": "test", "variant": 0}]
            rep = bstm.build(rows, self.token_map, split="train",
                             index_dir=pathlib.Path(d), limit=1)
            self.assertTrue(rep["valid"], rep["errors"])
            self.assertEqual(rep["rows"], 1)


class TestAishellSealedManifest(unittest.TestCase):
    def _write_wav(self, path: pathlib.Path, frames: int = 16000) -> None:
        import wave
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00" * frames)

    def test_build_namespaced_and_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            self._write_wav(root / "train" / "S0002" / "BAC009S0002W0122.wav", 16000)
            self._write_wav(root / "train" / "S0002" / "BAC009S0002W0123.wav", 32000)
            self._write_wav(root / "train" / "S0003" / "BAC009S0003W0001.wav", 16000)
            self._write_wav(root / "train" / "S0004" / "empty.wav", 0)
            excluded = []
            rows, hours = basm.build(root, excluded_empty=excluded)
            self.assertEqual(len(rows), 3)
            self.assertEqual(excluded, ["train/S0004/empty.wav"])
            self.assertEqual(set(hours), {"aishell-S0002", "aishell-S0003"})
            self.assertAlmostEqual(hours["aishell-S0002"], 3.0 / 3600.0, places=6)
            for r in rows:
                self.assertEqual(r["split"], "sealed")
                self.assertEqual(r["expected"], [])
                self.assertEqual(r["source_id"], "openslr-33-aishell1")
                self.assertEqual(len(r["pcm_sha256"]), 64)
                self.assertEqual(r["wav_sha256"], hashlib_sha256((root / r["path"]).read_bytes()))
                self.assertNotEqual(r["pcm_sha256"], r["wav_sha256"])
                self.assertTrue(r["speaker_id"].startswith("aishell-"))

    def test_rejects_wrong_sample_rate(self):
        import wave
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = root / "train" / "S0002" / "bad.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(p), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(b"\x00\x00" * 8000)
            with self.assertRaises(ValueError):
                basm.build(root)

    def test_transcript_screen(self):
        with tempfile.TemporaryDirectory() as d:
            t = pathlib.Path(d) / "tr.txt"
            t.write_text("BAC009S0002W0122 你 好 小 窝\nBAC009S0002W0123 今天 天气 不错\n",
                         encoding="utf-8")
            res = basm.screen_transcript(t)
            self.assertEqual(res["lines"], 2)
            self.assertEqual(res["keyword_hits"]["你好小窝"], 1)


class TestEnrichManifestHashes(unittest.TestCase):
    def test_enrich_adds_real_pcm_hash(self):
        import wave
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            wav = root / "A11_0.wav"
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x11\x22" * 100)
            m = root / "in.jsonl"
            m.write_text(json.dumps({"id": "A11_0", "speaker_id": "A11",
                                     "path": "A11_0.wav", "expected": []}) + "\n",
                         encoding="utf-8")
            out = root / "out.jsonl"
            emh.main(["--manifest", str(m), "--wav-dir", str(root),
                      "--source-id", "openslr-18-thchs30", "--split", "train",
                      "--out", str(out)])
            row = json.loads(out.read_text(encoding="utf-8").strip())
            self.assertEqual(row["pcm_sha256"], hashlib_sha256(b"\x11\x22" * 100))
            self.assertEqual(row["wav_sha256"], hashlib_sha256(wav.read_bytes()))
            self.assertEqual(row["source_id"], "openslr-18-thchs30")
            self.assertEqual(row["split"], "train")

            sealed_root = root / "sealed"
            rewrapped = sealed_root / "dev" / "S0002" / "rewrapped.wav"
            rewrapped.parent.mkdir(parents=True)
            raw = wav.read_bytes()
            junk_chunk = b"JUNK\x04\x00\x00\x00meta"
            riff_size = (int.from_bytes(raw[4:8], "little") + len(junk_chunk)).to_bytes(4, "little")
            rewrapped.write_bytes(raw[:4] + riff_size + raw[8:12] + junk_chunk + raw[12:])
            sealed, _ = basm.build(sealed_root)
            self.assertNotEqual(sealed[0]["wav_sha256"], row["wav_sha256"])
            self.assertEqual(sealed[0]["pcm_sha256"], row["pcm_sha256"])
            self.assertEqual(rig.check([row], sealed)["pcm_hash_overlap_count"], 1)


def hashlib_sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


class TestSelectFarSubset(unittest.TestCase):
    def test_greedy_min_speakers_reaches_exposure(self):
        hours = {"aishell-S1": 0.6, "aishell-S2": 0.5,
                 "aishell-S3": 0.4, "aishell-S4": 0.3}
        chosen, acc = sfs.select(hours, 1.1)
        self.assertEqual(chosen, ["aishell-S1", "aishell-S2"])
        self.assertAlmostEqual(acc, 1.1, places=4)

    def test_insufficient_total_raises(self):
        with self.assertRaises(ValueError):
            sfs.select({"aishell-S1": 0.5}, 10.0)


class TrainingLabelSourcePreflightTests(unittest.TestCase):
    """Both legal REAL_MODE label paths must be reported honestly."""

    def _gates(self, floor=2):
        return {"qualification": {"min_positive_per_keyword": floor}}

    def _review(self, index, keyword=1):
        text = {1: "你好小窝", 2: "小窝小窝"}[keyword]
        tokens = {1: ["ni3", "hao3", "xiao3", "wo1"],
                  2: ["xiao3", "wo1", "xiao3", "wo1"]}[keyword]
        return {"schema_version": 2, "evidence_class": "speech-like-audio-review-v2",
                "source_id": f"src-{index}", "file_sha256": f"{index:064x}",
                "pcm_sha256": f"{index + 1000:064x}", "source_family_id": "fam",
                "reviewer_id": "schema-test-only", "intended_text": text,
                "actual_text": text, "actual_tokens": tokens,
                "transcript_policy": "xiaowo-four-syllable-transcript-v1",
                "review_origin": "human", "allowed_purpose": "ctc-training-only",
                "speech_present": True, "review_revision": 1,
                "supersedes_review_sha256": None, "acoustic_complete": True,
                "kind": "positive", "keyword_id": keyword, "verdict": "accepted"}

    def test_empty_inputs_honest_fail(self):
        rep = tlsp.evaluate([], [], self._gates())
        self.assertFalse(rep["valid"])
        self.assertEqual(len(rep["blockers"]), 2)

    def test_human_v2_reviews_meet_floor(self):
        rows = [self._review(i, 1) for i in range(2)] + \
               [self._review(i + 10, 2) for i in range(2)]
        rep = tlsp.evaluate(rows, [], self._gates())
        self.assertTrue(rep["valid"], rep["blockers"])
        self.assertTrue(rep["paths"]["human_v2_review"]["ready"])
        self.assertFalse(rep["paths"]["three_asr_consensus"]["ready"])

    def _consensus_rows(self):
        rows = []
        for kw in (1, 2):
            for i in range(2):
                rec = acf.consensus_fixture()
                rec["keyword_id"] = kw
                rec["intended_text"] = rec["actual_text"] = {1: "你好小窝", 2: "小窝小窝"}[kw]
                rec["actual_tokens"] = {1: ["ni3", "hao3", "xiao3", "wo1"],
                                        2: ["xiao3", "wo1", "xiao3", "wo1"]}[kw]
                rec["source_id"] = f"c-src-{kw}-{i}"
                for obs in rec["observations"]:
                    obs["source_id"] = rec["source_id"]
                if kw == 2:
                    for oi, obs in enumerate(rec["observations"]):
                        obs["actual_text"] = "小窝，小窝。" if oi == 0 else "小窝小窝"
                acf.rebind_fixture(rec)
                rows.append(rec)
        return rows

    def test_consensus_labels_require_live_train_root(self):
        rows = self._consensus_rows()
        rep = tlsp.evaluate([], rows, self._gates())
        self.assertFalse(rep["valid"])
        self.assertFalse(rep["paths"]["three_asr_consensus"]["ready"])
        self.assertEqual(rep["paths"]["three_asr_consensus"]["invalid_records"], 4)
        self.assertTrue(any("PENDING_EXTERNAL_VERIFICATION" in b for b in rep["blockers"]))
        self.assertFalse(rep["source_verification"]["evidence_dir_provided"])

    def test_consensus_labels_meet_floor_with_verified_train_root(self):
        rows = self._consensus_rows()
        calls = []

        def resolve(row, *, evidence_dir=None, session=None):
            calls.append(("resolve", evidence_dir))
            return object()

        def verify(context, row):
            calls.append(("verify", None))
            return {"proof_sha256": "a" * 64}

        with mock.patch.object(tlsp.asr, "resolve_source_context", resolve), \
             mock.patch.object(tlsp.asr, "verify_source_context", verify):
            rep = tlsp.evaluate([], rows, self._gates(), evidence_dir="/evidence")
        self.assertTrue(rep["valid"], rep["blockers"])
        self.assertTrue(rep["paths"]["three_asr_consensus"]["ready"])
        self.assertTrue(rep["source_verification"]["evidence_dir_provided"])
        self.assertEqual(len(calls), 8)
        self.assertEqual({c[1] for c in calls if c[0] == "resolve"}, {"/evidence"})

    def test_consensus_rejected_when_resolver_has_no_train_root(self):
        rows = self._consensus_rows()
        with mock.patch.object(tlsp.asr, "resolve_source_context",
                               side_effect=ValueError("no production train root")):
            rep = tlsp.evaluate([], rows, self._gates(), evidence_dir="/evidence")
        self.assertFalse(rep["valid"])
        self.assertEqual(rep["paths"]["three_asr_consensus"]["invalid_records"], 4)
        self.assertTrue(any("no production train root" in e
                            for e in rep["paths"]["three_asr_consensus"]["first_errors"]))

    def test_v1_review_rejected(self):
        v1 = {"schema_version": 1, "evidence_class": "speech-like-audio-review-v1",
              "verdict": "accepted", "kind": "positive", "keyword_id": 1}
        rep = tlsp.evaluate([v1], [], self._gates())
        self.assertFalse(rep["valid"])
        self.assertEqual(rep["paths"]["human_v2_review"]["invalid_records"], 1)

    def test_broken_revision_chain_rejected(self):
        r1 = self._review(1, 1)
        r2 = dict(r1, review_revision=2, supersedes_review_sha256=None)
        rep = tlsp.evaluate([r1, r2], [], self._gates())
        self.assertFalse(rep["valid"])
        self.assertEqual(rep["paths"]["human_v2_review"]["invalid_records"], 1)


class SealedFarChainTests(unittest.TestCase):
    """One-command chain delegates verdicts and verifies artifact binding."""

    def _events(self, *, hours=35.0, false_accepts=0):
        samples = int(round(hours * 16000 * 3600))
        events = [[i * 1000, (i % 2) + 1, 0.9] for i in range(false_accepts)]
        return {
            "schema": conv57.SOURCE_SCHEMA,
            "models": {"m": "a" * 64},
            "streams": [{"samples": samples, "clips": 100,
                         "events": {"m": events}}],
        }

    def _bind(self, curve, events_data):
        curve["source_events_sha256"] = hashlib.sha256(
            json.dumps(events_data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return curve

    def _curve(self, events_data, *, false_accepts=0):
        if false_accepts:
            curve = make_sealed_far_curve(false_accepts=false_accepts)
        else:
            curve = nfc.build_curve(events_data, target_far=0.10,
                                    confidence=0.95,
                                    thresholds=[(0.70, 0.70)])
        return self._bind(curve, events_data)

    def _runner(self, events_data, curve):
        def run(argv):
            out = pathlib.Path(argv[argv.index("--out") + 1])
            script = pathlib.Path(argv[0]).name
            if script == "export_negative_events.py":
                out.write_text(json.dumps(events_data), encoding="utf-8")
            elif script == "negative57_far_curve.py":
                out.write_text(json.dumps(curve), encoding="utf-8")
            else:
                raise AssertionError(script)
            return ""
        return run

    def test_binding_detects_swap(self):
        events = self._events()
        curve = self._curve(events)
        self.assertTrue(rsfc.check_binding(curve, events))
        curve["source_events_sha256"] = "0" * 64
        self.assertFalse(rsfc.check_binding(curve, events))

    def test_missing_inputs_honest_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            rep = rsfc.run_chain(root / "no.jsonl", root / "no-wav",
                                 root / "no-model", root / "out",
                                 gates=ir.load_json(ir.DEFAULT_GATES))
            self.assertFalse(rep["valid"])
            self.assertEqual(len(rep["errors"]), 3)

    def _inputs(self, root):
        manifest = root / "m.jsonl"
        manifest.write_text("", encoding="utf-8")
        return manifest, root, root

    def test_clean_chain_writes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            events = self._events()
            curve = self._curve(events)
            rep = rsfc.run_chain(*self._inputs(root), root / "out",
                                 gates=ir.load_json(ir.DEFAULT_GATES),
                                 runner=self._runner(events, curve))
            self.assertTrue(rep["valid"], rep["errors"])
            for name in (rsfc.EVENTS_NAME, rsfc.CURVE_NAME,
                         rsfc.GATE_NAME, rsfc.SUMMARY_NAME):
                self.assertTrue((root / "out" / name).is_file(), name)

    def test_swapped_curve_blocks_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            events = self._events()
            curve = self._curve(events)
            curve["source_events_sha256"] = "0" * 64  # swapped artifact
            rep = rsfc.run_chain(*self._inputs(root), root / "out",
                                 gates=ir.load_json(ir.DEFAULT_GATES),
                                 runner=self._runner(events, curve))
            self.assertFalse(rep["valid"])
            self.assertTrue(any("does not bind" in e for e in rep["errors"]))

    def test_no_operating_point_blocks_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            events = self._events(false_accepts=200)
            curve = self._curve(events, false_accepts=200)
            rep = rsfc.run_chain(*self._inputs(root), root / "out",
                                 gates=ir.load_json(ir.DEFAULT_GATES),
                                 runner=self._runner(events, curve))
            self.assertFalse(rep["valid"])
            self.assertTrue(any("sealed FAR model" in e for e in rep["errors"]))


class CtecNegativeEventsTests(unittest.TestCase):
    """CTC checkpoint -> raw negative candidates in the sealed FAR schema."""

    SEQS = [[1, 2, 3, 4], [3, 4, 3, 4]]

    def test_kw1_match_emits_min_confidence(self):
        tokens = [0, 1, 1, 2, 3, 4, 0]
        confs = [0.1, 0.9, 0.5, 0.8, 0.7, 0.6, 0.1]
        events = ecne.collapse_events(tokens, confs, self.SEQS)
        self.assertEqual(events, [[5, 1, 0.6]])

    def test_kw2_match(self):
        tokens = [3, 4, 3, 4]
        confs = [0.9, 0.8, 0.7, 0.6]
        events = ecne.collapse_events(tokens, confs, self.SEQS)
        self.assertEqual(events, [[3, 2, 0.6]])

    def test_repeated_token_collapses_once(self):
        tokens = [3, 3, 3, 4, 4, 3, 3, 4]
        confs = [0.9] * 8
        events = ecne.collapse_events(tokens, confs, self.SEQS)
        self.assertEqual([e[1] for e in events], [2])
        self.assertEqual(events[0][0], 7)

    def test_non_matching_and_blank_emit_nothing(self):
        tokens = [0, 0, 1, 2, 0, 0]
        confs = [0.9] * 6
        self.assertEqual(ecne.collapse_events(tokens, confs, self.SEQS), [])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ecne.collapse_events([1, 2], [0.5], self.SEQS)

    def test_sequences_from_checkpoint(self):
        ckpt = {"keyword_sequences": [[1, 2, 3, 4], [3, 4, 3, 4]],
                "keyword_operating_points": [
                    {"keyword_id": 1}, {"keyword_id": 2}]}
        self.assertEqual(ecne.keyword_sequences(ckpt), self.SEQS)


class CtecRuntimeEventsTests(unittest.TestCase):
    """C runtime (KWSP) detections -> kws-negative57-events-v1 events."""

    def test_tsv_threshold_rewrite(self):
        text = "# id\ttext\tthreshold\ttokens\n1\t你好小窝\t0.550000\tni3 hao3\n"
        out = ecce.tsv_with_threshold(text, 0.001)
        lines = out.splitlines()
        self.assertEqual(lines[0], "# id\ttext\tthreshold\ttokens")
        self.assertEqual(lines[1], "1\t你好小窝\t0.001000\tni3 hao3")

    def test_tsv_threshold_range_checked(self):
        with self.assertRaises(ValueError):
            ecce.tsv_with_threshold("1\tx\t0.5\tni3\n", 0.0)

    def test_time_to_frame_matches_python_bridge(self):
        # C runtime 1.045s == Python bridge frame 51 (hop 320 @ 16k)
        self.assertEqual(ecce.time_to_frame(1.045), 51)

    def test_parse_detections_filters_stats(self):
        stdout = (
            '{"recording":"r","keyword_id":1,"time_s":1.045000,"confidence":0.768031}\n'
            '{"type":"stats","recording":"r","processed_samples":21351}\n'
        )
        events = ecce.parse_detections(stdout)
        self.assertEqual(events, [[51, 1, 0.768031]])


class CtecCFarChainTests(unittest.TestCase):
    """C-runtime sealed FAR chain — event/model binding + honest verdicts."""

    def _inputs(self, root):
        paths = {name: root / name for name in
                 ("manifest", "wav", "model.kwm", "tokens", "keywords.tsv", "runtime")}
        for p in paths.values():
            p.write_bytes(b"x")
        return paths

    def _events(self, *, hours=35.0):
        samples = int(round(hours * 16000 * 3600))
        return {
            "schema": conv57.SOURCE_SCHEMA,
            "models": {ecce.MODEL_NAME: "a" * 64},
            "streams": [{"samples": samples, "clips": 100,
                         "events": {ecce.MODEL_NAME: []}}],
        }

    def _curve(self, events, model_sha256="a" * 64):
        curve = nfc.build_curve(events, target_far=0.10, confidence=0.95,
                                thresholds=[(0.70, 0.70)])
        curve["source_events_sha256"] = hashlib.sha256(
            json.dumps(events, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        curve["models"][ecce.MODEL_NAME]["model_sha256"] = model_sha256
        return curve

    def _runner(self, events, curve):
        def run(argv):
            out = pathlib.Path(argv[argv.index("--out") + 1])
            script = pathlib.Path(argv[0]).name
            if script == "export_ctc_c_events.py":
                out.write_text(json.dumps(events), encoding="utf-8")
            elif script == "negative57_far_curve.py":
                out.write_text(json.dumps(curve), encoding="utf-8")
            else:
                raise AssertionError(script)
            return ""
        return run

    def test_missing_inputs_honest_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            rep = rccfc.run_chain(
                root / "no.jsonl", root / "no-wav", root / "no.kwm",
                root / "tokens", root / "kw.tsv", root / "runtime", root / "out",
                gates=ir.load_json(ir.DEFAULT_GATES))
            self.assertFalse(rep["valid"])
            self.assertEqual(len(rep["errors"]), 6)

    def test_clean_chain_writes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            events = self._events()
            model_sha = hashlib.sha256(p["model.kwm"].read_bytes()).hexdigest()
            curve = self._curve(events, model_sha)
            rep = rccfc.run_chain(
                p["manifest"], p["wav"], p["model.kwm"], p["tokens"],
                p["keywords.tsv"], p["runtime"], root / "out",
                gates=ir.load_json(ir.DEFAULT_GATES),
                runner=self._runner(events, curve))
            self.assertTrue(rep["valid"], rep["errors"])
            self.assertEqual(rep["model_sha256"], model_sha)
            for name in (rccfc.EVENTS_NAME, rccfc.CURVE_NAME,
                         rccfc.GATE_NAME, rccfc.SUMMARY_NAME):
                self.assertTrue((root / "out" / name).is_file(), name)

    def test_swapped_events_blocks_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            events = self._events()
            curve = self._curve(events,
                                hashlib.sha256(p["model.kwm"].read_bytes()).hexdigest())
            curve["source_events_sha256"] = "0" * 64
            rep = rccfc.run_chain(
                p["manifest"], p["wav"], p["model.kwm"], p["tokens"],
                p["keywords.tsv"], p["runtime"], root / "out",
                gates=ir.load_json(ir.DEFAULT_GATES),
                runner=self._runner(events, curve))
            self.assertFalse(rep["valid"])
            self.assertTrue(any("does not bind exported events" in e for e in rep["errors"]))

    def test_swapped_model_blocks_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            events = self._events()
            curve = self._curve(events, "0" * 64)
            rep = rccfc.run_chain(
                p["manifest"], p["wav"], p["model.kwm"], p["tokens"],
                p["keywords.tsv"], p["runtime"], root / "out",
                gates=ir.load_json(ir.DEFAULT_GATES),
                runner=self._runner(events, curve))
            self.assertFalse(rep["valid"])
            self.assertTrue(any("does not bind the KWSP model" in e for e in rep["errors"]))


class RetrainChainTests(unittest.TestCase):
    """One-shot post-unlock orchestration — step order, binding, honest stop."""

    def _inputs(self, root):
        names = ("labeled", "train-audio", "tokens", "keywords.tsv",
                 "sealed.jsonl", "sealed-wav", "runtime", "gates.json")
        paths = {n: root / n for n in names}
        for p in paths.values():
            p.write_bytes(b"x")
        paths["gates.json"].write_text(json.dumps(ir.load_json(ir.DEFAULT_GATES)),
                                       encoding="utf-8")
        return paths

    def _runner(self, *, audit_verdict="READY", far_valid=True,
                preflight_valid=True, seen=None, sha="a" * 64):
        def run(argv):
            script = pathlib.Path(argv[0]).name
            flag = ("--out" if "--out" in argv else
                    "--out-dir" if "--out-dir" in argv else "--output")
            out = pathlib.Path(argv[argv.index(flag) + 1]) if flag in argv else None
            is_dir = flag == "--out-dir"
            if seen is not None:
                seen.append(script)
            if script == "training_label_source_preflight.py":
                out.write_text(json.dumps({"valid": preflight_valid,
                                           "blockers": ["no labels"]}), encoding="utf-8")
            elif script == "build_train_manifest.py":
                out.write_text("", encoding="utf-8")
            elif script == "training_data_audit.py":
                out.write_text(json.dumps({"verdict": audit_verdict,
                                           "trainable": audit_verdict == "READY"}),
                               encoding="utf-8")
            elif script in ("train_ctc.py", "export_model.py"):
                out.write_bytes(b"x")
            elif script == "run_ctc_c_far_chain.py":
                out.mkdir(parents=True, exist_ok=True)
                (out / "chain-summary.json").write_text(
                    json.dumps({"valid": far_valid, "model_sha256": sha,
                                "errors": ["no operating point"]}), encoding="utf-8")
                (out / "far-curve.json").write_text("{}", encoding="utf-8")
            elif script == "retrain_acceptance.py":
                out.write_text(json.dumps({"valid": True, "errors": [],
                                           "expected_sha": argv[argv.index("--expected-model-sha256") + 1]}),
                               encoding="utf-8")
            else:
                raise AssertionError(script)
            return ""
        return run

    def _call(self, root, p, runner, *, with_preflight=False):
        kwargs = {"gates": p["gates.json"], "runner": runner}
        if with_preflight:
            kwargs["reviews"] = root / "reviews.jsonl"
            (root / "reviews.jsonl").write_bytes(b"x")
        return rrc.run_chain(
            p["labeled"], p["train-audio"], p["tokens"], p["keywords.tsv"],
            p["sealed.jsonl"], p["sealed-wav"], p["runtime"], root / "out", **kwargs)

    def test_missing_inputs_honest_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            rep = rrc.run_chain(
                root / "no.jsonl", root / "no-audio", root / "tokens",
                root / "kw.tsv", root / "sealed.jsonl", root / "wav",
                root / "runtime", root / "out", gates=root / "no-gates.json")
            self.assertFalse(rep["valid"])
            self.assertEqual(len(rep["errors"]), 8)
            self.assertEqual(rep["steps"], [])

    def test_clean_chain_forwards_model_sha(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            seen = []
            rep = self._call(root, p, self._runner(seen=seen), with_preflight=True)
            self.assertTrue(rep["valid"], rep["errors"])
            self.assertEqual(rep["model_sha256"], "a" * 64)
            self.assertEqual(seen, [
                "training_label_source_preflight.py", "build_train_manifest.py",
                "training_data_audit.py", "train_ctc.py", "export_model.py",
                "run_ctc_c_far_chain.py", "retrain_acceptance.py"])
            acc = json.loads((root / "out" / rrc.ACCEPTANCE_NAME).read_text(encoding="utf-8"))
            self.assertEqual(acc["expected_sha"], "a" * 64)
            self.assertTrue((root / "out" / rrc.SUMMARY_NAME).is_file())

    def test_evidence_dir_forwarded_to_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            (root / "consensus.jsonl").write_bytes(b"x")
            seen_argv = []

            def runner(argv):
                seen_argv.append(argv)
                return self._runner()(argv)

            rep = rrc.run_chain(
                p["labeled"], p["train-audio"], p["tokens"], p["keywords.tsv"],
                p["sealed.jsonl"], p["sealed-wav"], p["runtime"], root / "out",
                consensus=root / "consensus.jsonl", evidence_dir=root / "evidence",
                gates=p["gates.json"], runner=runner)
            self.assertTrue(rep["valid"], rep["errors"])
            preflight_argv = seen_argv[0]
            self.assertEqual(
                preflight_argv[preflight_argv.index("--evidence-dir") + 1],
                str(root / "evidence"))

    def test_preflight_block_stops_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            seen = []
            rep = self._call(root, p, self._runner(preflight_valid=False, seen=seen),
                             with_preflight=True)
            self.assertFalse(rep["valid"])
            self.assertTrue(any("preflight did not pass" in e for e in rep["errors"]))
            self.assertEqual(seen, ["training_label_source_preflight.py"])

    def test_not_ready_audit_stops_chain(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            seen = []
            rep = self._call(root, p, self._runner(audit_verdict="NO_TARGETS", seen=seen))
            self.assertFalse(rep["valid"])
            self.assertTrue(any("not READY" in e for e in rep["errors"]))
            self.assertEqual(seen, ["build_train_manifest.py", "training_data_audit.py"])

    def test_far_chain_fail_stops_before_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            p = self._inputs(root)
            seen = []
            rep = self._call(root, p, self._runner(far_valid=False, seen=seen))
            self.assertFalse(rep["valid"])
            self.assertNotIn("retrain_acceptance.py", seen)


if __name__ == "__main__":
    unittest.main()
