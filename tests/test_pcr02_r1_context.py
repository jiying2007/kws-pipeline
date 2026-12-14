import unittest

from tools.codex_assets.pcr02_r1_context import event_peaks, windows


class ContextWindows(unittest.TestCase):
    def test_repaired_peak_and_boundaries(self):
        rows = [{0: 1, 1027: 4}, {0: 1, 1401: 2}, {0: 0, 1813: 3, 1462: 1},
                {0: 2}, {0: 1, 2093: 2}]
        peaks = event_peaks(rows, 1, 0, 4)
        self.assertEqual(peaks[2], dict(frame=2, best=1813, target=1462,
                                         deficit=2, above_blank=1))
        self.assertEqual(peaks[3], dict(frame=4, best=2093))
        with self.assertRaises(ValueError):
            event_peaks(rows, 1, 0, 3)

    def test_phase_and_trim(self):
        clips = [bytes([i]) * (1280 + 2 * i) for i in range(6)]
        target = 4
        cases = list(windows(clips, target))
        self.assertEqual(cases[0], ("isolated", 0, clips[target]))
        self.assertEqual(len(cases), 4)
        for name, start, data in cases[1:]:
            count = int(name.split("-")[1])
            self.assertEqual(start % 480, sum(map(len, clips[:target])) // 2 % 480)
            self.assertEqual(data[2 * start:], clips[target])
            self.assertTrue(data.endswith(b"".join(clips[target - count:target + 1])))

    def test_bounds(self):
        self.assertEqual(len(list(windows([bytes(640)], 0))), 2)
        for index in (-1, 1):
            with self.assertRaises(ValueError):
                list(windows([bytes(640)], index))
