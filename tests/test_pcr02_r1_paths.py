"""Isolated CTC path tests. No model, audio or device required."""
import unittest

from tools.codex_assets.pcr02_r1_paths import frames, greedy, path_loss, veto_flags


class Paths(unittest.TestCase):
    def test_k1_event_alignment_and_margin(self):
        rows = [{0: 0, 1462: 1}, {0: 0, 2093: 1, 1600: 0.5}]
        self.assertEqual(veto_flags(rows, 1200), dict(adjacent=True, close_wo=True))
        rows[0][0] = 2
        rows[1][1600] = 0.49
        self.assertEqual(veto_flags(rows, 1200), dict(adjacent=False, close_wo=False))
        for sample in (720, 1199, 1680):
            with self.assertRaises(ValueError):
                veto_flags(rows, sample)
        rows[1][0] = 2
        with self.assertRaises(ValueError):
            veto_flags(rows, 1200)

    def test_blank_separates_repeated_labels(self):
        a, blank = {0: 0, 1: 5}, {0: 2, 1: 0}
        rows = [a, a, blank, a]
        self.assertEqual(greedy(rows), [(0, 1), (3, 1)])
        self.assertEqual(path_loss(rows, (1, 1)), 0)
        self.assertEqual(path_loss([a, a, a], (1, 1)), 5)

    def test_extra_competitor_and_wrong_token(self):
        a, b = {0: 0, 1: 5, 2: 2}, {0: 0, 1: 1, 2: 4}
        extra = {0: 2, 1: 1, 2: 0, 3: 5}
        self.assertEqual(path_loss([a, b], (1, 2)), 0)
        self.assertEqual(path_loss([a, extra, b], (1, 2)), 3)
        self.assertEqual(path_loss([a, a], (1, 2)), 3)

    def test_tie_can_have_zero_loss_without_greedy_hit(self):
        rows = [{1: 5, 0: 5}]
        self.assertEqual(greedy(rows), [])
        self.assertEqual(path_loss(rows, (1,)), 0)

    def test_trace_validation(self):
        line = b"R1_PATH 1600 1 2 3 4 5 6"
        self.assertEqual(greedy(frames(line, 720)), [(0, 1600)])
        for data in (line.replace(b"1600", b"1027"), line[:-1] + b"nan", line[:-2], b""):
            with self.assertRaises(ValueError):
                frames(data, 720)
        with self.assertRaises(ValueError):
            frames(line, 1200)
