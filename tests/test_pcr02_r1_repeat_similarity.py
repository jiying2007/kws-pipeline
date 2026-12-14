import importlib.util
import unittest

from tools.codex_assets import pcr02_r1_repeat_similarity as study


class RepeatStudy(unittest.TestCase):
    def test_anchors_preserve_blanks_and_collapse_adjacent(self):
        def path(labels):
            return [[int(i == label) for i in range(6)] for label in labels]

        self.assertEqual(study.anchors(path([0, 3, 3, 4, 0, 3, 5])), (1, 3, 5))
        self.assertIsNone(study.anchors(path([3, 0, 3, 4, 3])))
        self.assertIsNone(study.anchors(path([3, 4])))
        with self.assertRaises(ValueError):
            study.anchors([[1]])

    def test_cross_ties_are_not_separable(self):
        grid = {(0, 0): .4, (1, 1): .7, (0, 1): .4, (1, 0): .2}
        report = study.summarize(grid)
        self.assertEqual(report["same_above_cross"], 1)
        self.assertEqual(report["cross_kept"], 1)
        del grid[0, 1]
        with self.assertRaises(ValueError):
            study.summarize(grid)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_window_ignores_future(self):
        pcm = bytes(range(256)) * 75
        self.assertEqual(len(pcm), 2 * 9600)
        # The second window ends precisely at frame 31 plus eight frames.
        stop = 720 + 480 * (31 + 8)
        audio = bytes(2 * (stop - 19200)) + pcm * 2
        self.assertAlmostEqual(study.anchored_score(audio, (11, 31)), 1)
        self.assertAlmostEqual(study.anchored_score(audio + bytes(9000), (11, 31)), 1)
        with self.assertRaises(ValueError):
            study.anchored_score(audio[:-2], (11, 31))
        with self.assertRaises(ValueError):
            study.signature(bytes(2000))
