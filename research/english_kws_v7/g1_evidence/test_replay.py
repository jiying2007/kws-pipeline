import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).with_name("replay.py")
R = runpy.run_path(str(CLI))


class EvidenceReplayTest(unittest.TestCase):
    def tensor(self, symbols):
        v = R["VOCAB"]["iot"]
        return b"".join(struct.pack("<40f", *(float(label == sym) for label in v))
                        for sym in symbols)

    def test_local_pass_is_not_word_pass(self):
        self.assertEqual(R["observation"]("iot", self.tensor(["V", "V", "V"]), 3,
                                          [0., .08], ["V", "EH"], ["B", "EH"]),
                         (["V"], "PASS", False))

    def test_competitor_word_cancels_word_pass(self):
        self.assertEqual(R["observation"]("iot", self.tensor(["V", "EH", "B", "EH"]), 4,
                                          [0., .01], ["V", "EH"], ["B", "EH"]),
                         (["V", "EH", "B", "EH"], "UNKNOWN", False))

    def test_word_pass_is_not_local_pass(self):
        self.assertEqual(R["observation"]("iot", self.tensor(["V", "EH"]), 2,
                                          [0., .01], ["V", "EH"], ["B", "EH"]),
                         (["V", "EH"], "UNKNOWN", True))

    def test_ctc_keeps_repeated_phone_if_blank_separates(self):
        seq, _, _ = R["observation"]("iot", self.tensor(["V", "<blank>", "V"]), 3,
                                     [0., .08], ["V", "EH"], ["B", "EH"])
        self.assertEqual(seq, ["V", "V"])

    def test_score_tie_is_not_synthetic_blank(self):
        seq, _, _ = R["observation"]("iot", b"\0" * (40 * 4), 1,
                                     [0., .08], ["V", "EH"], ["B", "EH"])
        self.assertEqual(seq, ["TIE"])

    def test_nonfinite_tensor_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            R["observation"]("iot", struct.pack("<40f", float("nan"), *([0.] * 39)), 1,
                             [0., .08], ["V"], ["B"])

    def test_short_tensor_rejected(self):
        with self.assertRaisesRegex(ValueError, "tensor shape"):
            R["observation"]("iot", self.tensor(["V"]), 2, [0., .08], ["V"], ["B"])

    def test_invalid_probability_tensor_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid MAPS"):
            R["observation"]("maps", b"\0" * (61 * 4), 1, [0., .08], ["v"], ["b"])

    def test_duplicate_json_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            R["strict_json"](b'{"x":1,"x":2}')

    def test_json_infinity_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonstandard"):
            R["strict_json"](b'{"x":Infinity}')

    def test_duplicate_receipt_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            R["indexed"]([{"id": "a"}, {"id": "a"}], lambda row: row["id"])

    def test_unpinned_receipts_fail_actual_cli(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pins = d / "pins.json"
            pins.write_text(json.dumps({"audio.json": "a" * 64}))
            result = subprocess.run([sys.executable, "-I", "-S", "-B", "-OO", str(CLI),
                                     str(d), str(pins)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("independent input and observer receipt pins required", result.stderr)

    def test_drifted_file_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "receipt"
            f.write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                R["pinned"](f, R["digest"](b"old"))

    def test_symlink_rejected_even_when_bytes_match(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            f, g = d / "real", d / "link"
            f.write_bytes(b"exact")
            g.symlink_to(f)
            with self.assertRaisesRegex(ValueError, "not a regular"):
                R["pinned"](g, R["digest"](b"exact"))

    def test_articulatory_trace_identity_checked(self):
        with self.assertRaisesRegex(ValueError, "trace identity"):
            R["trace_phones"]("articulatory", b'{"id":"other","phones":[]}', "expected")


if __name__ == "__main__":
    unittest.main()
