"""Seventh protocol selection and admission behavior using invented gate fixtures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automation"))
import english_kws_dual_track_v7_admit as admission


class SeventhAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.packet = self.root / "packet"
        self.packet.mkdir()
        self.output = self.root / "out"
        self.args = dict(registration_sha256=admission.seventh.REGISTRATION)

    def test_failure_refuses_before_any_dataset_or_model_output(self):
        receipt = {"batches": {"scorer_blind": {"passed": False}}}
        with patch.object(admission.seventh, "replay", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "SEVENTH_REGISTERED_G1_BLIND_FAILED"):
                admission.run(self.packet, self.output, **self.args)
        self.assertFalse(self.output.exists())

    def test_verified_g1_alone_still_requires_a_g2_packet(self):
        receipt = {"batches": {"scorer_blind": {"passed": True}}}
        with patch.object(admission.seventh, "replay", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "SEVENTH_REGISTERED_G2_PACKET_REQUIRED"):
                admission.run(self.packet, self.output, **self.args)
        self.assertFalse(self.output.exists())

    def test_cannot_mix_sixth_plan_and_seventh_registration(self):
        plan = {"final_ipa": {"protocol_sha256": admission.composite.PROTOCOL}}
        (self.packet / "EXECUTION_PLAN.json").write_text(json.dumps(plan))
        with patch.object(admission.seventh, "replay") as replay:
            with self.assertRaisesRegex(ValueError, "CONFLICTING_REGISTERED_G1_PROTOCOLS"):
                admission.run(self.packet, self.output, **self.args)
            replay.assert_not_called()

    def test_public_commit_must_serve_the_frozen_bytes(self):
        module = admission.seventh
        raw = b'{"training_authority":false}\n'
        pin = {"path": "example.json", "sha256": module.sha(raw)}
        with patch.object(module, "git", return_value=raw):
            document, returned = module.public(self.root, "a" * 40, pin)
        self.assertIs(document["training_authority"], False)
        self.assertEqual(returned, raw)
        with patch.object(module, "git", return_value=raw + b" "):
            with self.assertRaisesRegex(ValueError, "SEVENTH_PUBLISHED_BYTES"):
                module.public(self.root, "a" * 40, pin)
        with patch.object(module, "git") as git:
            with self.assertRaisesRegex(ValueError, "SEVENTH_PUBLIC_GIT_COMMIT"):
                module.public(self.root, "main", pin)
            git.assert_not_called()

    def test_diagnostic_has_no_training_snapshots(self):
        with patch.object(admission.seventh, "replay") as replay:
            with self.assertRaisesRegex(ValueError, "DIAGNOSTIC_HAS_NO_TRAINING_SNAPSHOTS"):
                admission.run(
                    self.packet, self.output, snapshots_output=self.root / "snapshots",
                    verify_g1="blind", **self.args
                )
            replay.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
