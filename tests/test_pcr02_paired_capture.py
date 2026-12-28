import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import wave

from tools.codex_assets import pcr02_paired_capture as capture
from tools.codex_assets import pcr02_field_pair as field


class PairedCaptureTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan = self.root / "plan"
        self.audio = self.root / "audio"
        self.output = self.root / "reviewed"
        capture.write_plan(argparse.Namespace(output=self.plan, participants=4, holdout=2,
                                              sessions=2, repeats=1, seed=271843))
        self.tasks = json.loads((self.plan / "plan.json").read_text())["tasks"]
        with (self.plan / "sessions.csv").open(newline="") as source:
            self.sessions = list(csv.DictReader(source))
        for session in self.sessions:
            session.update(room_id="test-room", device_id="test-device", route_sha256="9" * 64,
                           distance_m="1", azimuth_deg="0", consent_scope="research-kws-development")
        self.reviews = []
        for index, task in enumerate(self.tasks):
            path = self.path(task)
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(struct.pack("<h", index + 1) + bytes(318))
            self.reviews.append(dict(recording=task["recording"], heard_text=task["prompt"],
                                     start_sample=5, end_sample=150, reviewed="yes"))
        self.fill("sessions.csv", capture.SESSION_FIELDS, self.sessions)
        self.fill("review.csv", capture.REVIEW_FIELDS, self.reviews)

    def fill(self, name, fields, rows):
        with (self.plan / name).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def path(self, task):
        return self.audio / task["speaker_id"] / task["session_id"] / f"{task['recording']}.wav"

    def invoke(self, syllable_review=None):
        return capture.intake(argparse.Namespace(plan=self.plan, audio_root=self.audio, output=self.output,
                                                syllable_review=syllable_review))

    def syllable_items(self):
        items = []
        for role in ("fit", "holdout"):
            task = next(row for row in self.tasks if row["cohort"] == role and row["keyword"] == 2)
            with wave.open(str(self.path(task))) as file:
                digest = sha256(file.readframes(file.getnframes())).hexdigest()
            intervals = zip(task["prompt"], (5, 26, 80, 126), (25, 50, 125, 150))
            items.append(dict(recording=task["recording"], pcm_sha256=digest,
                              syllables=[list(row) for row in intervals]))
        return items

    def write_syllable_review(self, items):
        path = self.plan / "syllable-review.json"
        path.write_text(json.dumps(dict(schema="pcr02-syllable-review-v1", recordings=items)), encoding="utf-8")
        return path

    def test_split_manifest_counts_same_session_pairs_and_no_overwrite(self):
        receipt = self.invoke()
        fit, hold = [json.loads((self.output / f"{role}.json").read_text())["recordings"]
                     for role in ("fit", "holdout")]
        self.assertFalse({row["speaker_id"] for row in fit} & {row["speaker_id"] for row in hold})
        for rows, role in ((fit, "fit"), (hold, "holdout")):
            self.assertEqual(len(rows), 24)
            self.assertEqual(sum(bool(row["expected"]) for row in rows), 8)
            self.assertEqual(set(receipt["reviewed_prompt_counts"][role].values()), {4})
            self.assertFalse(receipt["structural_checks"][role]["training_authority"])
        with (self.output / "holdout-clips.jsonl").open() as source:
            cases = field.inputs(self.audio, source)
        with (self.output / "holdout-word-ends.jsonl").open() as source:
            endpoints = field.word_ends(source, cases)
        self.assertEqual(len(cases), len(hold))
        self.assertEqual({case[0] for case in cases.values()}, {"human_clip"})
        self.assertEqual(len(endpoints), 8)
        self.assertEqual(set(endpoints.values()), {150})
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_rejects_duplicate_pcm_across_cohorts(self):
        left = next(row for row in self.tasks if row["cohort"] == "fit")
        right = next(row for row in self.tasks if row["cohort"] == "holdout")
        shutil.copyfile(self.path(left), self.path(right))
        with self.assertRaisesRegex(ValueError, "duplicate PCM"):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_rejects_no_consent_and_transcript_mismatch(self):
        self.sessions[0]["consent_scope"] = ""
        self.fill("sessions.csv", capture.SESSION_FIELDS, self.sessions)
        with self.assertRaisesRegex(ValueError, "consent"):
            self.invoke()
        self.sessions[0]["consent_scope"] = "research-kws-development"
        self.fill("sessions.csv", capture.SESSION_FIELDS, self.sessions)
        self.reviews[0]["heard_text"] = "小窝"
        self.fill("review.csv", capture.REVIEW_FIELDS, self.reviews)
        with self.assertRaisesRegex(ValueError, "reviewed utterance"):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_syllable_review_preserves_sample_intervals_and_split(self):
        items = self.syllable_items()
        receipt = self.invoke(self.write_syllable_review(items))
        for role, item in zip(("fit", "holdout"), items):
            body = (self.output / f"{role}-syllables.jsonl").read_bytes()
            row = json.loads(body)
            self.assertEqual(row["recording"], item["recording"])
            self.assertEqual(row["syllables"], item["syllables"])
            self.assertEqual(row["samples"], 160)
            self.assertEqual(row["keyword_id"], 2)
            self.assertEqual(receipt["syllable_review"][role]["sha256"], sha256(body).hexdigest())
            self.assertFalse(receipt["structural_checks"][role]["training_authority"])

    def test_syllable_review_rejects_mismatched_pcm_and_overlaps(self):
        items = self.syllable_items()
        expected = items[0]["pcm_sha256"]
        items[0]["pcm_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "PCM identity"):
            self.invoke(self.write_syllable_review(items))
        items[0]["pcm_sha256"] = expected
        items[0]["syllables"][2][1] = 49
        with self.assertRaisesRegex(ValueError, "syllable order"):
            self.invoke(self.write_syllable_review(items))
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
