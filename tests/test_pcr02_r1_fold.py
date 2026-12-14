import struct
import unittest
from tools.codex_assets.pcr02_r1_fold import merge_row, fold


class FoldTest(unittest.TestCase):
    def test_only_selected_row_and_bias(self):
        fp, pkg = bytearray(757215*4), bytearray(1960140)
        delta = [0.5, -0.25] + [0.0]*138 + [1.5]
        merge_row(fp, pkg, 1462, delta)
        self.assertEqual(struct.unpack_from("<2f", fp, 4*(390474+1462*140)), (0.5, -0.25))
        self.assertEqual(struct.unpack_from("<2f", pkg, len(pkg)-1120), (0.5, -0.25))
        self.assertEqual(struct.unpack_from("<2b", pkg, 88+390474*4+1462*140), (127, -64))
        self.assertEqual(struct.unpack_from("<f", pkg, len(pkg)-2800-2601*4+1462*4), (1.5,))
        self.assertEqual(pkg[-560:], bytes(560))
        self.assertEqual(pkg[:88+390474*4], bytes(88+390474*4))

    def test_drift(self):
        with self.assertRaises(ValueError):
            fold(b"", b"", b"")
        with self.assertRaises(ValueError):
            merge_row(bytearray(), bytearray(), 1027, [0.0]*141)
        with self.assertRaises(ValueError):
            merge_row(bytearray(), bytearray(), 2093, [float("nan")]*141)
        with self.assertRaises(ValueError):
            merge_row(bytearray(757215*4), bytearray(1960140-1), 2093, [0.0]*141)
