"""Small synthetic link maps and ARM byte ranges. No ARM execution."""
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.codex_assets.pcr02_map_audit import (
    check_code, check_import, consumer_evidence, digest, member_text, relink_digest, text_ranges,
    verify_symbols,
)


class Consumers(unittest.TestCase):
    def test_bind_independent_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            original, copy = (Path(folder) / n for n in ("original", "copy"))
            original.write_bytes(b"tested")
            copy.write_bytes(b"tested")
            expected = digest(original)
            self.assertEqual(relink_digest(copy, original, expected), expected)
            with self.assertRaises(ValueError):
                relink_digest(original, original, expected)
            copy.write_bytes(b"new")
            with self.assertRaises(ValueError):
                relink_digest(copy, original, expected)
            original.write_bytes(b"new")
            with self.assertRaises(ValueError):
                relink_digest(copy, original, expected)

    def test_archive_reason(self):
        target = "/sdk/lib/libpcr02_wake.a(pcr02_r1.c.o)"
        caller = "/out//libai.a(wakeup_test.user.arm.o) (pcr02_open)"
        args = Path("/sdk"), Path("/out/libai.a"), "wakeup_test.user.arm.o"
        check_import([target, caller], *args)
        for lines in ([target], [target, caller.replace("libai", "libapp")],
                      [target, caller.replace("open", "reset")],
                      ["Discarded input sections", target, caller],
                      [target.replace("/sdk", "/old"), caller]):
            with self.assertRaises(ValueError):
                check_import(lines, *args)

    def test_verify_object_and_symbols(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            obj = root / "modules/app/src/app_diag/provider/app_diag_ai_provider.user.arm.o"
            obj.parent.mkdir(parents=True)
            obj.write_bytes(b"obj")
            obj.with_suffix(".d").write_text(str(obj) + ": source.c")
            link = root / "r1-link-check/prog_tool.map"
            link.parent.mkdir()
            link.write_text("/sdk/lib/libpcr02_wake.a(pcr02_r1.c.o)\n"
                            f"{root}/libs/arm/libs/glibc/11.1.0/static/libapp.a({obj.name}) (pcr02_open)\n")
            refs = "U pcr02_open\nU pcr02_feed\nU pcr02_close\nU pcr02_reset\n"
            def verify(*outputs):
                with patch("subprocess.check_output", side_effect=outputs):
                    return consumer_evidence(root, Path("/sdk"), "arm-", "prog_tool")
            self.assertEqual(verify(obj.name, b"obj", refs)["member"], obj.name)
            for outputs in [(obj.name, b"wrong"), (obj.name, b"obj", refs.replace("feed", "other")),
                            (obj.name + "\n" + obj.name,), ("",)]:
                with self.assertRaises(ValueError):
                    verify(*outputs)
            obj.with_suffix(".d").write_text("other.o: source.c")
            with self.assertRaises(ValueError):
                verify()


def image():
    raw = bytearray(128)
    raw[:7] = b"\x7fELF\x01\x01\x01"
    struct.pack_into("<HH", raw, 16, 2, 40)
    struct.pack_into("<I", raw, 28, 52)
    struct.pack_into("<HH", raw, 42, 32, 1)
    struct.pack_into("<8I", raw, 52, 1, 96, 4096, 0, 32, 32, 5, 4)
    raw[96:104] = b"ab1234cd"
    return raw


def obj():
    raw = bytearray(256)
    raw[:7] = b"\x7fELF\x01\x01\x01"
    struct.pack_into("<HH", raw, 16, 1, 40)
    struct.pack_into("<I", raw, 32, 52)
    struct.pack_into("<HHH", raw, 46, 40, 4, 1)
    struct.pack_into("<10I", raw, 92, 0, 3, 0, 0, 212, 7, 0, 0, 1, 0)
    struct.pack_into("<10I", raw, 132, 1, 1, 6, 0, 220, 8, 0, 0, 4, 0)
    struct.pack_into("<10I", raw, 172, 0, 9, 0, 0, 228, 8, 0, 2, 4, 8)
    raw[212:219] = b"\0.text\0"
    raw[220:228] = b"ab0000cd"
    struct.pack_into("<II", raw, 228, 2, 10)
    return raw


class MapAudit(unittest.TestCase):
    def test_pending_pic_only_accepts_expected_symbols(self):
        raw = obj() + bytes(256)
        struct.pack_into("<H", raw, 48, 6)
        struct.pack_into("<10I", raw, 92, 0, 3, 0, 0, 300, 7, 0, 0, 1, 0)
        struct.pack_into("<10I", raw, 132, 1, 1, 6, 0, 308, 16, 0, 0, 4, 0)
        struct.pack_into("<10I", raw, 172, 0, 9, 0, 0, 324, 24, 4, 2, 4, 8)
        struct.pack_into("<10I", raw, 212, 0, 2, 0, 0, 348, 48, 5, 1, 4, 16)
        struct.pack_into("<10I", raw, 252, 0, 3, 0, 0, 396, 60, 0, 0, 1, 0)
        raw[300:307] = b"\0.text\0"
        raw[397:419] = b"_GLOBAL_OFFSET_TABLE_\0"
        raw[419:433] = b"pcr02_partial\0"
        for i, name in enumerate((1, 23), 1):
            struct.pack_into("<IIIBBH", raw, 348+16*i, name, 0, 0, 16, 0, 0)
        for i, (symbol, kind) in enumerate(((1, 25), (2, 26), (2, 26))):
            struct.pack_into("<II", raw, 324+8*i, 4*i, symbol*256+kind)
        with self.assertRaises(ValueError):
            member_text(raw)
        self.assertEqual(member_text(raw, pending_sdk=True)[1], set(range(12)))
        for offset, value in ((419, 88), (397, 90), (324, 2), (329, 3), (340, 16),
                              (340, 4), (344, 3), (392, 0), (196, 6), (236, 6)):
            bad = raw.copy()
            bad[offset] = value
            with self.subTest(offset=offset, value=value), self.assertRaises(ValueError):
                member_text(bad, pending_sdk=True)

    def test_compact_mel_rejects_dense_input(self):
        path = "/sdk/lib.a(pcr02_mel.c.o)"
        line = " .text 0x1000 0x8 " + path
        sources = {path: "r1_mel_frame"}
        self.assertIn("r1_mel_frame", text_ranges([line], sources, compact_mel=True))
        for dense in ("/sdk/lib.a(reference64_fbank.c.o)", "0x1008 r1d_fbank_fbank_frame"):
            with self.assertRaises(ValueError):
                text_ranges([line, dense], sources, compact_mel=True)

    def test_single_provider(self):
        line = " .text 0x1000 0x8 /sdk/lib.a(a.o)"
        paths = {"/sdk/lib.a(a.o)": "test"}
        ranges = text_ranges([line], paths)
        verify_symbols(["00001001 00000008 T test"], ranges)
        for lines in ([], [line, line], [line.replace("/sdk", "/old")], [line, "LOAD libmsc.so"]):
            with self.assertRaises(ValueError):
                text_ranges(lines, paths)
        for lines in ([], ["1000 9 T test"], ["1000 8 U test"], ["1000 8 T test"] * 2):
            with self.assertRaises(ValueError):
                verify_symbols(lines, ranges)

    def test_mask_only_relocations(self):
        objects = {"test": member_text(obj())}
        ranges = {"test": (4096, 4104)}
        result = check_code(image(), ranges, objects)
        self.assertEqual(result, dict(checked_bytes=4, relocation_bytes=4))
        for pos in (96, 103, 76):
            raw = image()
            raw[pos] ^= 1
            with self.assertRaises(ValueError):
                check_code(raw, ranges, objects)

    def test_reject_unknown_and_invalid_relocations(self):
        for offset, kind in ((0, 99), (5, 10), (6, 30)):
            raw = obj()
            struct.pack_into("<II", raw, 228, offset, kind)
            with self.assertRaises(ValueError):
                member_text(raw)
        with self.assertRaises(ValueError):
            member_text(obj()[:230])
