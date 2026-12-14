import contextlib
import io
import json
import shutil
import struct
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_narrowband as nb


class Narrowband(unittest.TestCase):
    def test_plan_requires_exactly_the_matching_channel_for_reference(self):
        def invoke(*args):
            data = {"negative": (b"aa", []), "mixed": (b"bb", [(1, 0, 1)]),
                    "negative_alaw": (b"cc", []), "mixed_alaw": (b"dd", [(1, 0, 1)])}
            argv = ["audit", "--root", ".", "--ffmpeg", __file__, *args]
            out = io.StringIO()
            with patch("sys.argv", argv), patch.object(nb, "streams", return_value=data), \
                    contextlib.redirect_stdout(out):
                nb.main()
            return [json.loads(line) for line in out.getvalue().splitlines()]

        plan = invoke("--plan")
        self.assertEqual(len(plan), 4)
        for row in plan:
            self.assertNotIn("targets", row)
            row.update(completed=True, slots=[], delivery_samples=[])

        def verify(rows):
            with patch.object(nb.Path, "open", return_value=io.StringIO(
                    "\n".join(map(json.dumps, rows)))) as opened:
                # Keep artifact hashing independent of the reference stream.
                with patch.object(nb.Path, "read_bytes", return_value=b"ffmpeg"):
                    result, = invoke("--reference", "reference", "--dry-run")
                opened.assert_called_once()
                return result

        self.assertTrue(verify(plan)["vendor_rows_checked"])
        for rows in (plan[:-1], plan+plan[:1], plan[1:]+[dict(plan[0], pcm_sha256="0"*64)]):
            with self.assertRaises(ValueError):
                verify(rows)

    @patch.object(nb, "convert")
    def test_odd_sample_count_only_discards_final_sample(self, convert):
        convert.side_effect = [b"ab", b"12345678"]
        self.assertEqual(nb.narrowband("ff", b"123456"), b"123456")
        convert.assert_called_with("ff", b"ab", "alaw", "s16le")

    @patch.object(nb, "convert")
    def test_linear_requires_two_bytes_per_downsampled_point(self, convert):
        convert.side_effect = [b"abcd", b"12345678", b"ab"]
        self.assertEqual(nb.narrowband("ff", b"123456", True), b"123456")
        convert.assert_called_with("ff", b"abcd", "pcm8", "s16le")
        with self.assertRaises(ValueError):
            nb.narrowband("ff", b"123456", True)

    @patch.object(nb, "convert")
    def test_no_padding_or_silent_truncation(self, convert):
        for data, outputs in [(b"", []), (b"x", []), (b"123456", [b"a"]),
                              (b"123456", [b"abc"]), (b"12345678", [b"ab", b"123456"]),
                              (b"12345678", [b"ab", b"1234567890"])]:
            with self.subTest(data=data, outputs=outputs), self.assertRaises(ValueError):
                convert.side_effect = outputs
                nb.narrowband("ff", data)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_real_odd_and_even_streams_preserve_peak_position(self):
        for n in (3200, 3201):
            data = struct.pack("<"+"h"*n, *[24000 if i == 1600 else 0 for i in range(n)])
            for linear in (False, True):
                decoded = nb.narrowband(shutil.which("ffmpeg"), data, linear)
                self.assertNotEqual(decoded, data)
                samples = struct.unpack("<"+"h"*n, decoded)
                self.assertEqual(samples.index(max(samples)), 1600)

    @patch.object(nb.soak, "development_clips", return_value=[(1, b"aa")])
    @patch.object(nb.soak, "load", return_value=({1: ["a", "b"]}, {"a": b"aa", "b": b"bb"}))
    def test_changed_source_rejected_before_conversion(self, load, clips):
        with self.assertRaisesRegex(ValueError, "Changed development input"):
            nb.streams(nb.Path("."), "unused")
