#!/usr/bin/env python3
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plan"))

import convert_iford_gate44b_events as converter  # noqa: E402


class ConvertIfordGate44bEventsTest(unittest.TestCase):
    def test_convert_cli(self) -> None:
        payload = {
            "schema": converter.SCHEMA,
            "configuration": {"lo": 0.25, "hi": 1.0},
            "suites": {
                "mixed": {
                    "spans": [[0, 10, 1, "pcm-pos"], [10, 20, 0, "pcm-neg"]],
                    "events": [[5, 1, 0.8, "candidate"], [12, 2, 0.4, "stream"]],
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            events_path = root / "events.json"
            events_path.write_text(json.dumps(payload), encoding="utf-8")
            out_dir = root / "out"
            self.assertEqual(0, converter.main([
                "--events", str(events_path), "--out-dir", str(out_dir),
            ]))
            refs = [json.loads(line) for line in
                    (out_dir / "references.jsonl").read_text(encoding="utf-8").splitlines()]
            dets = [json.loads(line) for line in
                    (out_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()]
            meta = json.loads((out_dir / "adapter-meta.json").read_text(encoding="utf-8"))
        self.assertEqual(2, len(refs))
        self.assertEqual(2, len(dets))
        self.assertEqual("iford44b-mixed-0000", refs[0]["recording"])
        self.assertEqual("iford44b-mixed-0001", refs[1]["recording"])
        self.assertAlmostEqual(0.2, dets[0]["time_s"])
        self.assertAlmostEqual(0.8, dets[0]["confidence"])
        self.assertAlmostEqual(0.08, dets[1]["time_s"])
        self.assertAlmostEqual(0.4, dets[1]["confidence"])
        self.assertEqual(1, dets[0]["keyword_id"])
        self.assertEqual(2, dets[1]["keyword_id"])
        self.assertEqual("per-event", meta["suites"]["mixed"]["confidence_source"])
        self.assertEqual(2, meta["detections"])

    def test_bad_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "bad.json"
            path.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                converter.load_events(path)


if __name__ == "__main__":
    unittest.main()
