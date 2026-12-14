import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_shiftfit as s


class ShiftFitTest(unittest.TestCase):
    def test_balanced_phase_schedule_and_exclusion(self):
        train = [(1, "a", (1,), b"aa"), (3, "b", (2,), b"bb")]
        fit = s.jobs(train, [])
        self.assertEqual(len(fit), 4)
        views = {key: clip for key, (clip, _, _) in fit.items()}
        seen = []
        def record(torch, samples, anchors):
            self.assertEqual(anchors, [(b"bb", None, (2,))])
            seen.append([pcm for pcm, _, _ in samples])
            return b"", {}
        with patch.object(s.a, "classifier"), patch.object(
                s.a, "features", side_effect=lambda t,h,e,p: (p, None)), patch.object(
                s.a, "fit", side_effect=record):
            s.fitting(None, b"", None, train, views, {"a": (3,)})
        self.assertEqual(seen[0], [b"bb"] + [s.a.padded(b"bb")] * 3)
        self.assertEqual(seen[1], sum(([b"bb"] + [s.a.padded(b"bb", ms)] * 3
                                      for ms in (0, 10, 20)), []))

    def test_regression_accounting(self):
        weights = {((1,), "single"): b"a", ((1,), "shift"): b"b"}
        cases = [("far", 5, (1,), 1, b"aa", 0), ("far", 6, (1,), 0, b"bb", 5)]
        def replay(exe, pcm, flag, buf):
            return ([1] if (buf == b"a") == (b"aa" in pcm) else []), None
        with patch.object(s.a, "run", side_effect=replay):
            result = s.evaluate(None, weights, cases)
        self.assertEqual(result["far"][5]["loss"], 1)
        self.assertEqual(result["totals"]["far/0"]["added"], 1)
