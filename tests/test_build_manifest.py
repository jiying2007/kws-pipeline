#!/usr/bin/env python3
"""Tests for the dataset manifest builder."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plan"))

import build_manifest as bm  # noqa: E402


def wav_bytes(samples: int, rate: int = 16000) -> bytes:
    data = b"\x00\x00" * samples
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    chunks = (
        b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", len(data)) + data
    )
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class BuildTests(unittest.TestCase):
    def test_hashes_and_durations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.wav").write_bytes(wav_bytes(8000))
            (root / "b.pcm").write_bytes(b"\x00" * 64000)
            metadata = root / "metadata.jsonl"
            write_jsonl(metadata, [
                {"id": "t1", "split": "train", "path": "a.wav",
                 "speaker_id": "spk-1", "source_id": "src-1", "room_id": "room-1"},
                {"id": "d1", "split": "dev", "path": "b.pcm",
                 "speaker_id": "spk-2", "source_id": "src-2", "room_id": "room-2"},
            ])
            report = bm.build(metadata, root, root / "manifest.jsonl",
                              root / "check.json")
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["counts"], {"train": 1, "dev": 1, "sealed": 0})
            rows = [json.loads(line) for line in
                    (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            wav = wav_bytes(8000)
            payload = wav[wav.index(b"data") + 8:]
            self.assertEqual(rows[0]["pcm_sha256"],
                             hashlib.sha256(payload).hexdigest())
            self.assertEqual(rows[0]["file_sha256"],
                             hashlib.sha256(wav).hexdigest())
            self.assertAlmostEqual(rows[0]["duration_s"], 0.5)
            self.assertAlmostEqual(rows[1]["duration_s"], 2.0)
            self.assertTrue((root / "check.json").exists())

    def test_declared_payload_hash_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            wav = wav_bytes(1600)
            (root / "a.wav").write_bytes(wav)
            payload = wav[wav.index(b"data") + 8:]
            metadata = root / "metadata.jsonl"
            write_jsonl(metadata, [
                {"id": "t1", "split": "train", "path": "a.wav",
                 "pcm_sha256": hashlib.sha256(payload).hexdigest(),
                 "speaker_id": "spk-1", "source_id": "src-1", "room_id": "room-1"},
            ])
            report = bm.build(metadata, root, root / "manifest.jsonl")
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["rows"], 1)

    def test_missing_file_and_bad_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.wav").write_bytes(wav_bytes(1600))
            metadata = root / "metadata.jsonl"
            write_jsonl(metadata, [
                {"id": "t1", "split": "train", "path": "missing.wav",
                 "speaker_id": "spk-1"},
                {"id": "t2", "split": "train", "path": "a.wav",
                 "pcm_sha256": "0" * 64, "speaker_id": "spk-1"},
            ])
            report = bm.build(metadata, root, root / "manifest.jsonl")
            self.assertFalse(report["valid"])
            self.assertEqual(report["rows"], 0)
            self.assertEqual(len(report["errors"]), 2)

    def test_cross_split_leak_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.wav").write_bytes(wav_bytes(1600))
            (root / "b.wav").write_bytes(wav_bytes(3200))
            metadata = root / "metadata.jsonl"
            write_jsonl(metadata, [
                {"id": "t1", "split": "train", "path": "a.wav",
                 "speaker_id": "spk-shared", "source_id": "src-1", "room_id": "room-1"},
                {"id": "d1", "split": "dev", "path": "b.wav",
                 "speaker_id": "spk-shared", "source_id": "src-2", "room_id": "room-2"},
            ])
            report = bm.build(metadata, root, root / "manifest.jsonl")
            self.assertFalse(report["valid"])
            self.assertTrue(report["check"]["group_leaks"])
            self.assertTrue(any("speaker_id" in error for error in report["errors"]))

    def test_duplicate_pcm_across_splits_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            payload = wav_bytes(1600)
            (root / "a.wav").write_bytes(payload)
            (root / "copy.wav").write_bytes(payload)
            metadata = root / "metadata.jsonl"
            write_jsonl(metadata, [
                {"id": "t1", "split": "train", "path": "a.wav",
                 "speaker_id": "spk-1", "source_id": "src-1", "room_id": "room-1"},
                {"id": "d1", "split": "dev", "path": "copy.wav",
                 "speaker_id": "spk-2", "source_id": "src-2", "room_id": "room-2"},
            ])
            report = bm.build(metadata, root, root / "manifest.jsonl")
            self.assertFalse(report["valid"])
            self.assertTrue(report["check"]["pcm_duplicate_leaks"])

    def test_absolute_path_rejected_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            audio = root / "a.wav"
            audio.write_bytes(wav_bytes(1600))
            metadata = root / "metadata.jsonl"
            write_jsonl(metadata, [
                {"id": "t1", "split": "train", "path": str(audio),
                 "speaker_id": "spk-1", "source_id": "src-1", "room_id": "room-1"},
            ])
            report = bm.build(metadata, root, root / "manifest.jsonl")
            self.assertFalse(report["valid"])
            self.assertEqual(report["rows"], 0)

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.wav").write_bytes(wav_bytes(1600))
            clean = root / "clean.jsonl"
            write_jsonl(clean, [
                {"id": "t1", "split": "train", "path": "a.wav",
                 "speaker_id": "spk-1", "source_id": "src-1", "room_id": "room-1"},
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                code = bm.main(["--metadata", str(clean), "--root", str(root),
                                "--out", str(root / "manifest.jsonl")])
            self.assertEqual(code, 0)
            self.assertTrue((root / "manifest.jsonl").exists())

            leaky = root / "leaky.jsonl"
            write_jsonl(leaky, [
                {"id": "t1", "split": "train", "path": "a.wav",
                 "speaker_id": "spk-shared", "source_id": "src-1", "room_id": "room-1"},
                {"id": "d1", "split": "dev", "path": "a.wav",
                 "speaker_id": "spk-shared", "source_id": "src-2", "room_id": "room-2"},
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                code = bm.main(["--metadata", str(leaky), "--root", str(root),
                                "--out", str(root / "leaky-manifest.jsonl")])
            self.assertEqual(code, 1)

    def test_wav_duration_rejects_garbage(self):
        self.assertIsNone(bm.wav_duration_s(b"not a wav file"))
        self.assertIsNone(bm.wav_duration_s(wav_bytes(1600)[:20]))


if __name__ == "__main__":
    unittest.main()
