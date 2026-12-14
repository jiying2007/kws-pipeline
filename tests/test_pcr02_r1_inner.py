import unittest
from unittest.mock import patch

from tools.codex_assets.pcr02_r1_inner import a, measure, repeats, trim_join


class InnerTest(unittest.TestCase):
    def test_partial_repetition(self):
        first = b"ab"*9600
        clean = {"a": (1, b"short"), "b": (2, first + b"cd"*9600)}
        with patch.object(a, "load", return_value=(clean, {})), patch(
                "tools.codex_assets.pcr02_r1_inner.quiet_cut", return_value=len(first)):
            probes = list(repeats(None))
        self.assertEqual(len(probes), 6)
        self.assertEqual(probes[-1], ("repeat480", "1-90", 0,
                                      first + bytes(90*32) + first[-480*32:]))

    def test_trim(self):
        self.assertEqual(trim_join(b"ab"*481, b"cd"*481, 60), b"abcd")
        for ms in (0, -1, 120):
            with self.assertRaises(ValueError):
                trim_join(b"ab"*481, b"cd"*481, ms)

    def test_recovery_or_extra(self):
        k2 = (2, 720, 10000)
        gained = measure(2, [], [k2])
        self.assertEqual((gained["gain"], gained["new_k2"]), (1, 1))
        repeated = measure(2, [k2], [k2, (2, 40000, 60000)])
        self.assertEqual((repeated["loss"], repeated["wrong_multiple"]), (1, 1))
        negative = measure(0, [], [k2])
        self.assertEqual(negative["added"], 1)

    def test_distinguish_timing_from_count(self):
        k2 = (2, 720, 10000)
        later = (2, 1200, 10480)
        row = measure(2, [k2], [later])
        self.assertEqual(row["trace_changed"], 1)
        self.assertEqual(row["gain"] + row["loss"], 0)
        self.assertEqual(measure(2, [k2], [k2])["trace_changed"], 0)
        changed = measure(0, [(1, 720, 10000)], [k2])
        self.assertEqual(changed["added"], 0)
        self.assertEqual(changed["new_k2"], 1)
