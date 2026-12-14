import unittest

from tools.codex_assets import pcr02_r1_speech_edges as edges


class SpeechEdgesTests(unittest.TestCase):
    def test_grid_delays_the_same_onset_and_preserves_length(self):
        right = b"AB" + bytes(19198)
        rows = list(edges.suffix_grid([(bytes(19200), right)], b"XY"))
        self.assertEqual(len(rows), 15 * 6)
        for phase, _, _, start, stop, gap, data in rows:
            self.assertEqual(start, 9600 + phase * 16)
            self.assertEqual(len(data), stop*2 + 19200)
            self.assertEqual(data[start*2:stop*2], b"XY")
            if gap == "quiet":
                self.assertEqual(data[stop*2:], bytes(19200))
            else:
                self.assertEqual(data.index(b"AB"), stop*2 + int(gap)*32)

    def test_central_crop_keeps_sample_alignment_and_distinct_recordings(self):
        data = {"z": b"zz"*9600, "a": b"ab", "b": b"01"+b"xy"*9600+b"2345"}
        self.assertEqual(edges.excerpts(data, data), [b"xy"*9600, b"zz"*9600])
        with self.assertRaises(ValueError):
            edges.excerpts(["a", "z"], data)

    def test_replace_context_without_moving_target(self):
        a, b = b"ab"*9600, b"cd"*9600
        for gap in (0, 120):
            views = dict(edges.variants(a, b, b"XY", 2, gap))
            self.assertEqual(len(views), 4)
            for wave in views.values():
                self.assertEqual(len(wave), 38466)
                self.assertEqual(wave[19264:19266], b"XY")
            n = gap*32
            self.assertEqual(views["both"], bytes(64)+a[:19200-n]+bytes(n)+b"XY"+bytes(n)+b[n:])
            self.assertEqual(views["before"][19266:], bytes(19200))
            self.assertEqual(views["after"][:19264], bytes(19264))

    def test_first_peak_must_belong_to_target(self):
        def check(bounds):
            return edges.classify(2, 9600, 19200, [(2, 24960)], [bounds])
        self.assertEqual(check((2, 18, 34)), "outside")
        self.assertEqual(check((2, 19, 49)), "outside")
        self.assertEqual(check((2, 19, 48)), "hit")
        self.assertEqual(check((2, 39, 48)), "outside")
        with self.assertRaises(ValueError):
            check((1, 19, 30))
        self.assertEqual(edges.classify(0, 0, 19200, [], []), "quiet")
