import unittest
from unittest.mock import patch
from tools.codex_assets import pcr02_r1_retry as retry


class Retry(unittest.TestCase):
    def test_window(self):
        for frame in range(200):
            end = 720 + frame*480
            left, stop = retry.window(end, 200000)
            self.assertEqual(left % 480, 160)
            self.assertLessEqual(stop-left, 33600)
            self.assertEqual(stop % 640, 0)
            self.assertTrue(640 <= stop-end < 1280)
            self.assertIsNone(retry.window(end, stop-1))

    def test_gate(self):
        rows = []
        for token in (1462, 2093, 1462, 1479):
            row = {0:0, 1027:-1, 1401:-1, 1462:-1, 2093:-1, 1479:-1}
            row[token] = 10
            rows.append(row)
        rows[-1][2093] = 9
        event = (2160, 2, 720, 0)
        self.assertEqual(list(retry.decisions(rows, [])), [(event, "rescue")])
        rows[-1][2093] = 8.99
        self.assertEqual(list(retry.decisions(rows, [])), [])
        for value, kind in [(11, "check"), (11.01, "direct")]:
            rows[-1][2093] = value
            self.assertEqual(list(retry.decisions(rows, [event])), [(event, kind)])
        with self.assertRaises(ValueError):
            list(retry.decisions(rows, [(2500, 1, 720, 0)]))

    def test_local_alignment(self):
        event = (18000, 2, 5000, 0)
        self.assertTrue(retry.confirmed([(15400, 2, 4800, 0)], 200, event))
        for row in [(15399, 2, 4800, 0), (15400, 1, 4800, 0), (15400, 2, 2399, 0)]:
            self.assertFalse(retry.confirmed([row], 200, event))

    def test_early_repeat_is_not_suppressed(self):
        output = {key: [] for key in ("rescue", "confirm", "both")}
        a, b = (12000, 2, 720, 0), (31200, 2, 20000, 0)
        retry.merge(output, a, "direct", True)
        retry.merge(output, b, "rescue", True)
        self.assertEqual(output["rescue"], [a])
        retry.merge(output, b, "check", False)
        self.assertEqual(output["rescue"], [a, b])
        self.assertEqual(output["confirm"], [a])
        self.assertEqual(output["both"], [a])

    @patch.object(retry, "frames", return_value=[])
    @patch.object(retry, "decisions", return_value=[((2160, 2, 720, 0), "rescue")])
    @patch.object(retry, "run")
    def test_model_drift(self, run, decisions, frames):
        run.side_effect = [(b"", [], ("m", "p"), 0), (b"", [], ("m2", "p"), 0)]
        with self.assertRaisesRegex(ValueError, "Model"):
            retry.trial(("a", "b"), [(2, bytes(10000))])

    @patch.object(retry, "frames", return_value=[])
    @patch.object(retry, "decisions", return_value=[((2160, 2, 720, 0), "rescue")])
    @patch.object(retry, "run")
    def test_second_pass(self, run, decisions, frames):
        miss = (b"", [], ("m", "p"), 5)
        hit = (b"", [(2160, 2, 720, 0)], ("m", "p"), 10)
        for second, expected in ((miss, 0), (hit, 1)):
            run.side_effect = [miss, hit, second]
            counts = retry.trial(("a", "b"), [(2, bytes(10000))], strict=True)
            self.assertEqual(counts["rescue_hit"], expected)
            self.assertEqual(counts["second_yes"], expected)
            self.assertEqual(counts["cpu_ns"], 10 + second[-1])
