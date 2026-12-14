"""No real model weights are needed to test the private row contract."""
from hashlib import sha256
from pathlib import Path
import tempfile
import struct
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_protected_row as protected


class ProtectedRow(unittest.TestCase):
    def test_one_eighth_includes_bias_and_pins_identity(self):
        a = struct.pack("<141f", *range(141))
        b = struct.pack("<141f", *(x - 8 for x in range(141)))
        result = protected.interpolate(a, b)
        self.assertEqual(struct.unpack("<141f", result), tuple(range(-1, 140)))
        with self.assertRaises(ValueError):
            protected.interpolate(a, b[:-1])
        self.assertEqual(protected.identity(protected.EIGHTH),
                         "d6df2da7251e4312d93c0c40e9351994adc23fbedadaa2acc7001b74ac1fbfd7")
        with self.assertRaises(ValueError):
            protected.identity("0" * 64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wo"
            with patch.object(protected, "EIGHTH", sha256(result).hexdigest()):
                with self.assertRaises(ValueError):
                    protected.save(path, result)
                protected.save(path, result, eighth=True)
                self.assertEqual(path.read_bytes(), result)
                with self.assertRaises(FileExistsError):
                    protected.save(path, result, eighth=True)

    def test_distinct_model_identity(self):
        self.assertNotEqual(protected.EVENT, protected.early.pack.PACK)
        self.assertEqual(protected.EVENT, "382798f2d98710e3b9eefbd05708540282bd65fd437524f4f897a541cd29dd99")

    def test_private_output_pinned_and_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"row"
            row = bytes(564)
            for invalid in (row, row[:-1], row+b"x"):
                with self.assertRaises(ValueError):
                    protected.save(path, invalid)
                self.assertFalse(path.exists())
            with patch.object(protected, "ROW", sha256(row).hexdigest()):
                protected.save(path, row)
                self.assertEqual(path.stat().st_mode & 0o077, 0)
                with self.assertRaises(FileExistsError):
                    protected.save(path, row)
                self.assertEqual(path.read_bytes(), row)
