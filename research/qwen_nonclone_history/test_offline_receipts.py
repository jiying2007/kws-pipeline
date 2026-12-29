"""Public metadata and offline fixture checks for the archived Qwen pilot."""

import json
from pathlib import Path
import tempfile
import unittest

from balanced_order import ORDINALS, validate_ordinals
from output_size import LIMIT, OutputBoundError, observed_output_size

HERE = Path(__file__).resolve().parent


class OfflineReceiptTests(unittest.TestCase):
    def test_balanced_order_and_failed_slot_denominator(self):
        order = json.loads((HERE / "balanced-order.json").read_text(encoding="utf-8"))
        self.assertTrue(validate_ordinals(order["producer_ordinals"]))
        self.assertEqual(order["fixed_denominator"], 64)
        self.assertEqual(sorted(ORDINALS), list(range(64)))
        self.assertFalse(order["drop_failed_or_unfavorable_slots"])
        for start in range(0, 64, 16):
            batch = ORDINALS[start:start + 16]
            self.assertEqual([sum(slot // 16 == preset for slot in batch)
                              for preset in range(4)], [4, 4, 4, 4])
        for edited in (list(ORDINALS[1:]), list(reversed(ORDINALS)), [False, *ORDINALS[1:]]):
            with self.assertRaises(ValueError):
                validate_ordinals(edited)

    def test_pilot_and_expansion_keep_separate_denominators(self):
        pilot = json.loads((HERE / "pilot-asr-public-run-metadata.json").read_text(encoding="utf-8"))
        expanded = json.loads((HERE / "nonclone64-public-run-metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(pilot["tts"]["generated_files"], 4)
        self.assertEqual(pilot["asr"]["successful_complete_calls"], 12)
        self.assertEqual(pilot["asr"]["machine_requested_text_matches"], 3)
        self.assertFalse(pilot["asr"]["training_admitted"])
        self.assertEqual(expanded["observed"]["verified_native_wavs"], 64)
        self.assertEqual(expanded["scope"]["asr_screen"], "pending")
        self.assertFalse(expanded["scope"]["training_admitted"])

    def test_bounded_scanner_tallies_files_and_refuses_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "payload"
            payload.write_bytes(b"123")
            self.assertEqual(observed_output_size(root), 3)
            with payload.open("ab") as stream:
                stream.truncate(LIMIT + 1)
            with self.assertRaises(OutputBoundError):
                observed_output_size(root)

    def test_bounded_scanner_refuses_output_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "alias").symlink_to(root, target_is_directory=True)
            with self.assertRaises(OutputBoundError):
                observed_output_size(root)


if __name__ == "__main__":
    unittest.main()
