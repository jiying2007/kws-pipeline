"""Synthetic ELF bounds and embedded payload tests."""
import struct
import unittest

from tools.codex_assets.pcr02_link_audit import load_segments, locate, payloads, protected_rows, support_identity, terminal_row


def image():
    data = bytearray(192)
    data[:7] = b"\x7fELF\x01\x01\x01"
    struct.pack_into("<HH", data, 16, 2, 40)
    struct.pack_into("<I", data, 28, 52)
    struct.pack_into("<I", data, 36, 0x5000400)
    struct.pack_into("<HH", data, 42, 32, 1)
    struct.pack_into("<8I", data, 52, 1, 96, 0x1010, 0, 64, 64, 5, 16)
    data[112:116] = b"test"
    return data


class LinkAudit(unittest.TestCase):
    def test_xiao_rejects_wrong_row_and_base(self):
        from tools.codex_assets.pcr02_r1_band_fit import MODEL
        for base in (MODEL, "0" * 64):
            with self.assertRaisesRegex(ValueError, "Unexpected XIAO SDK input"):
                support_identity(base, bytes(2256))

    def test_terminal_requires_protected_chain(self):
        with self.assertRaisesRegex(ValueError, "XIAO SDK requires terminal"):
            payloads(None, xiao_sdk=b"bad")
        with self.assertRaisesRegex(ValueError, "requires protected"):
            payloads(None, terminal_pack=b"bad")
        with self.assertRaisesRegex(ValueError, "Unexpected terminal source"):
            terminal_row(bytes(1960140))

    def test_protected_wo_layout(self):
        rows = b"x" * 560 + b"w" * 560 + b"XiaoOld!"
        wo = b"p" * 560 + b"New!"
        self.assertEqual(protected_rows(rows, wo), b"x" * 560 + b"p" * 560 + b"XiaoNew!")
        for a, b in ((rows[:-1], wo), (rows, wo + b"0")):
            with self.assertRaises(ValueError):
                protected_rows(a, b)
        with self.assertRaisesRegex(ValueError, "tempo suffix"):
            payloads(None, protected_wo=wo)

    def test_event_digest_is_read_only_c_string(self):
        data = image()
        data[121:125] = b"hex\0"
        self.assertEqual(locate(data, b"hex\0", load_segments(data), name="event_digest"), 121)
        data[124] = 65
        with self.assertRaises(ValueError):
            locate(data, b"hex\0", load_segments(data), name="event_digest")

    def test_suffix_alignment_only_for_reference_rows(self):
        data = image()
        data[124:128] = b"rows"
        self.assertEqual(locate(data, b"rows", load_segments(data), name="k1_rows"), 124)
        self.assertEqual(locate(data, b"rows", load_segments(data), name="terminal_row"), 124)
        for name in (None, "varied.r1hq8", "frontend.f32le"):
            with self.assertRaises(ValueError):
                locate(data, b"rows", load_segments(data), name=name)
        with self.assertRaises(ValueError):
            locate(data, b"ows", load_segments(data), name="k1_rows")

    def test_exact_aligned_once(self):
        data = image()
        self.assertEqual(locate(data, b"test", load_segments(data)), 112)
        for value in (b"absent", b"est"):
            with self.assertRaises(ValueError):
                locate(data, value, load_segments(data))
        data[176:180] = b"test"
        with self.assertRaises(ValueError):
            locate(data, b"test", load_segments(data))

    def test_reject_wrong_arch_writable_and_truncated(self):
        for offset, value in ((18, 62), (36, 0), (76, 6), (68, 500), (28, 180)):
            data = image()
            struct.pack_into("<I", data, offset, value)
            with self.assertRaises(ValueError):
                load_segments(data)

    def test_exclude_nonloaded_bytes_and_boundary_crossing(self):
        for offset in (158, 176):
            data = image()
            data[offset:offset + 4] = b"more"
            with self.assertRaises(ValueError):
                locate(data, b"more", load_segments(data))
