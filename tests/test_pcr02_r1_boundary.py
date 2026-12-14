from types import SimpleNamespace
import unittest

from tools.codex_assets import pcr02_r1_boundary as study


class BoundaryTest(unittest.TestCase):
    def test_split_preserves_bias_and_row_position(self):
        half = 141 * 8
        first = bytes(half - 1) + b"A"
        second = b"B" + bytes(half - 1)
        self.assertEqual(study.split_rows(first + second),
                         (first + bytes(half), bytes(half) + second))
        with self.assertRaises(ValueError):
            study.split_rows(first)

    def test_extension(self):
        original = [(1, 720, 1200)]
        study.check_prefix(original, original + [(2, 1680, 2160)], 1680)
        with self.assertRaises(ValueError):
            study.check_prefix([], original, 1200)
        with self.assertRaises(ValueError):
            study.check_prefix(original, [(1, 1200, 1200)], 1680)

    def test_trace(self):
        proc = SimpleNamespace(stderr=b"R1_BOUNDS 1 0 1", stdout=b'{"end_sample":1200}')
        self.assertEqual(study.bounds(proc, [1]), [(1, 720, 1200)])
        with self.assertRaises(ValueError):
            study.bounds(proc, [2])
        proc.stdout = b'{"end_sample":1199}'
        with self.assertRaises(ValueError):
            study.bounds(proc, [1])

    def test_context_matrix(self):
        clip = b"X" * 3000
        cases = study.contexts(clip, b"Y" * 9000)
        self.assertEqual(cases["raw"], clip)
        self.assertEqual(cases["both"], study.a.padded(clip))
        self.assertEqual(cases["lead"] + bytes(8000), cases["both"])
        self.assertEqual(bytes(19200) + cases["tail"], cases["both"])
        self.assertEqual(cases["adjacent"], clip + b"Y" * 8000)
        with self.assertRaises(ValueError):
            study.contexts(clip, bytes(7998))
