#!/usr/bin/env python3
"""Tests for the IFORD chain replay adapter."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
for folder in ("eval", "plan"):
    path = ROOT / folder
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import iford_chain_adapter as ca  # noqa: E402
import iteration_report as ir  # noqa: E402
import reproduce_chain_baseline as rcb  # noqa: E402


SPANS = [
    [0, 10, 1, "a" * 64],
    [10, 20, 0, "b" * 64],
    [20, 30, 2, "c" * 64],
]
EVENTS = [[5, 1], [12, 1], [25, 2]]


class ChainAdapterTests(unittest.TestCase):
    def test_convert_maps_events_to_slots(self):
        refs, dets, meta = ca.convert_events(
            EVENTS, SPANS, suite="mixed", prefix="test"
        )
        self.assertEqual(meta["positive_slots"], 2)
        self.assertEqual(meta["negative_slots"], 1)
        self.assertEqual(len(dets), 3)
        self.assertEqual(refs[1]["expected"], [])
        self.assertEqual(refs[1]["scenario"], "mixed")
        self.assertAlmostEqual(dets[0]["time_s"], 0.2)
        self.assertAlmostEqual(dets[1]["time_s"], 0.08)
        self.assertEqual(dets[2]["recording"], refs[2]["recording"])
        summary, _, _ = ir._evaluate(refs, dets, 150.0, 500.0)
        self.assertEqual(summary["expected"], 2)
        self.assertEqual(summary["matched"], 2)
        self.assertEqual(summary["negative_recording_false_accepts"], 1)

    def test_per_event_confidences(self):
        refs, dets, meta = ca.convert_events(
            EVENTS, SPANS, confidences=[0.9, 0.2, 0.7]
        )
        self.assertEqual(meta["confidence_source"], "per-event")
        self.assertEqual([item["confidence"] for item in dets], [0.9, 0.2, 0.7])
        with self.assertRaises(ValueError):
            ca.convert_events(EVENTS, SPANS, confidences=[0.5])

    def test_event_outside_slot_table_rejected(self):
        with self.assertRaises(ValueError):
            ca.convert_events([[99, 1]], SPANS)

    def test_select_events_shapes(self):
        self.assertEqual(ca.select_events({"events": EVENTS}), EVENTS)
        self.assertEqual(
            ca.select_events({"old_cal": {"events": EVENTS}}, "old_cal"), EVENTS
        )
        nested = {"mixed": {"old56": {"events": EVENTS}}}
        self.assertEqual(ca.select_events(nested, "old56", "mixed"), EVENTS)
        with self.assertRaises(ValueError):
            ca.select_events(nested, "old_cal", "mixed")

    def test_iford_style_counts(self):
        counts = rcb.iford_style_counts(EVENTS, SPANS)
        self.assertEqual(counts, {
            "hits_1": 1, "hits_2": 1,
            "negative_events": 1, "wrong_or_multiple": 0,
        })

    def test_cli_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "spans.json").write_text(
                json.dumps({"schema": "iford-spans-v1", "slots": SPANS}),
                encoding="utf-8",
            )
            report = {"mixed": {"old56": {"events": EVENTS}}}
            (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = ca.main([
                    "--spans", str(root / "spans.json"),
                    "--report", str(root / "report.json"),
                    "--variant", "old56", "--suite", "mixed",
                    "--out-dir", str(root / "out"),
                ])
            self.assertEqual(code, 0)
            self.assertTrue((root / "out" / "references.jsonl").exists())
            self.assertTrue((root / "out" / "detections.jsonl").exists())
            meta = json.loads((root / "out" / "adapter-meta.json").read_text())
            self.assertEqual(meta["schema"], "iford-chain-adapter-v1")
            self.assertEqual(meta["slots"], 3)


if __name__ == "__main__":
    unittest.main()
