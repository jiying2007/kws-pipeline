import subprocess
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_residual as residual


class Residual(unittest.TestCase):
    def test_end_rival(self):
        rows = [{}] * 41
        peaks = [(0, 1462), (10, 2093), (30, 1462), (40, 1479)]
        rows[40] = {0: 1., 2093: 2., 1479: 3.}
        self.assertEqual(residual.shadow(rows, peaks), 1479)
        for key, value in [(0, 2.), (1479, 3.001)]:
            changed = rows[:-1] + [{**rows[-1], key: value}]
            self.assertIsNone(residual.shadow(changed, peaks))
        self.assertIsNone(residual.shadow(rows, [(0, 1027)] + peaks[1:]))
        self.assertIsNone(residual.shadow(rows, peaks[:2] + [(31, 1462), peaks[-1]]))
        self.assertIsNone(residual.shadow(rows, peaks[:-1] + [(41, 1479)]))
        self.assertIsNone(residual.shadow(rows, peaks[:-1] + [(40, 2093)]))

    @patch.object(residual, "replay")
    def test_vetoes_are_distinct(self, run):
        out = b'{"keyword_id":2,"slot":0,"end_sample":720}\n'
        for other, house, expected in [(1479, 9, (1, 1)), (1600, 9, (0, 1)), (1479, 8, (1, 0))]:
            stats = (f"R1_PATH {other} 0 0 0 0 10 {house}\nR1_WU 9 0 {house}\n"
                     "bytes=1440 events=1 cpu_ns=1\n").encode()
            run.return_value = subprocess.CompletedProcess([], 0, out, stats)
            flags = residual.inspect(None, bytes(1440))[-1]
            self.assertEqual((flags["veto"], flags["both1"]), expected)
        run.return_value = subprocess.CompletedProcess([], 0, out, stats.replace(b"R1_WU", b"NO"))
        with self.assertRaises(ValueError):
            residual.inspect(None, bytes(1440))
