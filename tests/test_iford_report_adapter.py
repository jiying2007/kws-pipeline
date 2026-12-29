#!/usr/bin/env python3
"""Tests for the IFORD replay report adapter."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import iford_report_adapter as adapter  # noqa: E402
import iteration_report as ir  # noqa: E402
sys.path.insert(0, str(ROOT / "plan"))
import reproduce_baseline as rb  # noqa: E402


def synthetic_report():
    return {
        "suite": "repeat",
        "seconds": 3.0,
        "slots": [
            [0, 25, 1, "a" * 64],
            [25, 50, 2, "b" * 64],
            [50, 75, 0, "c" * 64],
        ],
        "results": {
            "continuous": {
                "rows": [
                    {"label": 1, "events": [1], "hit_blocks": [10],
                     "confidence": [0.91]},
                    {"label": 2, "events": [], "hit_blocks": []},
                    {"label": 0, "events": [1], "hit_blocks": [60],
                     "confidence": [0.5]},
                ]
            }
        },
    }


class AdapterTests(unittest.TestCase):
    def test_convert_matches_harness(self):
        refs, dets, meta = adapter.convert(synthetic_report(), "continuous")
        self.assertEqual(len(refs), 3)
        self.assertEqual(len(dets), 2)
        self.assertEqual(meta["positive_slots"], 2)
        self.assertEqual(meta["negative_slots"], 1)
        self.assertAlmostEqual(refs[0]["duration_s"], 1.0)
        self.assertAlmostEqual(dets[0]["time_s"], 0.4)
        self.assertAlmostEqual(dets[1]["time_s"], 0.4)
        summary, _, _ = ir._evaluate(refs, dets, 150.0, 500.0)
        self.assertEqual(summary["expected"], 2)
        self.assertEqual(summary["matched"], 1)
        self.assertAlmostEqual(summary["frr"], 0.5)
        self.assertEqual(summary["negative_recording_false_accepts"], 1)
        self.assertAlmostEqual(summary["negative_recording_audio_hours"], 1.0 / 3600.0)

    def test_missing_mode_rejected(self):
        with self.assertRaises(ValueError):
            adapter.convert(synthetic_report(), "reset")

    def test_cli_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            report_path = tmp / "report.json"
            report_path.write_text(json.dumps(synthetic_report()), encoding="utf-8")
            out_dir = tmp / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = adapter.main(["--report", str(report_path),
                                     "--mode", "continuous",
                                     "--out-dir", str(out_dir)])
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "references.jsonl").exists())
            self.assertTrue((out_dir / "detections.jsonl").exists())
            self.assertTrue((out_dir / "adapter-meta.json").exists())
            lines = (out_dir / "references.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)


    def test_reproduce_baseline_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            report_path = tmp / "report.json"
            report_path.write_text(json.dumps(synthetic_report()), encoding="utf-8")
            result = rb.reproduce(report_path, "continuous", tmp / "out", 0.10)
            self.assertEqual(result["summary"]["expected"], 2)
            self.assertEqual(result["summary"]["matched"], 1)
            self.assertEqual(result["adapter"]["slots"], 3)
            self.assertIsNotNone(result["selected"])
            self.assertTrue((tmp / "out" / "baseline-reproduction.json").exists())


if __name__ == "__main__":
    unittest.main()
