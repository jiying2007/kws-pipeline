import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from tools.codex_assets.pcr02_negative_review import (
    REVIEW_FIELDS,
    collect,
    load_candidate,
    sha,
    write_batches,
)
from tools.codex_assets.pcr02_operating_point import sealed_speakers


class PCR02NegativeReviewTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.candidate = self.root / "candidate.jsonl"
        rows = []
        for number in (1, 2, 3):
            body = number.to_bytes(2, "little") * (16_000 * 24)
            encoded = io.BytesIO()
            with wave.open(encoded, "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                handle.writeframes(body)
            wav = encoded.getvalue()
            name = f"sample-{number}.wav"
            (self.root / name).write_bytes(wav)
            rows.append(dict(id=f"sample-{number}", path=name, samples=len(body) // 2, expected=[],
                             pcm_sha256=sha(body), wav_sha256=sha(wav)))
        self.candidate.write_text("".join(json.dumps(row) + "\n" for row in rows))
        _, self.rows = load_candidate(self.candidate, 1)
        self.review = self.root / "submitted.csv"

    def submit(self, *rows):
        with self.review.open("w", newline="") as file:
            writer = csv.DictWriter(file, REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def decision(self, clip, verdict):
        return dict(self.rows[clip], verdict=verdict, reviewer_id="reviewer-1")

    def test_batches_are_bounded_and_blank_batches_do_not_count_as_review(self):
        batch_dir = self.root / "batches"
        self.assertEqual(write_batches(self.rows, batch_dir), 2)
        self.assertEqual([r["batch"] for r in self.rows.values()], ["0001", "0001", "0002"])
        counts, negatives = collect(self.rows, self.root, sorted(batch_dir.glob("*.csv")))
        self.assertEqual(counts, {"unreviewed": 3})
        self.assertEqual(negatives, [])

    def test_collect_accepts_only_reviewed_negatives_with_matching_audio(self):
        self.submit(self.decision("sample-1", "negative"), self.decision("sample-2", "uncertain"),
                    self.decision("sample-3", "target"))
        counts, negatives = collect(self.rows, self.root, [self.review])
        self.assertEqual(counts, {"negative": 1, "uncertain": 1, "target": 1, "unreviewed": 0})
        self.assertEqual(negatives[0]["pcm_sha256"], self.rows["sample-1"]["pcm_sha256"])
        self.assertEqual(negatives[0]["source_sha256"], self.rows["sample-1"]["source_sha256"])
        self.assertEqual(len(negatives[0]["negative_review_sha256"]), 64)
        self.assertEqual(len(negatives), 1)
        seal = json.dumps(dict(schema="pcr02-r1-sealed-cohort-v1", recordings=negatives)).encode()
        receipt = dict(scope="sealed", seal_sha256=sha(seal), recordings=negatives)
        self.assertEqual(sealed_speakers(receipt, seal), {})
        (self.root / "sample-1.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "WAV hash drift"):
            collect(self.rows, self.root, [self.review])

    def test_rejects_mismatched_candidate_binding_duplicate_and_missing_reviewer(self):
        row = self.decision("sample-1", "negative")
        self.submit(dict(row, batch="0002"))
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            collect(self.rows, self.root, [self.review])
        self.submit(row, row)
        with self.assertRaisesRegex(ValueError, "duplicate human review"):
            collect(self.rows, self.root, [self.review])
        self.submit(dict(row, reviewer_id=""))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            collect(self.rows, self.root, [self.review])
