import json
import unittest
from types import SimpleNamespace

from tools.codex_assets.pcr02_r1_probe import evaluate, feature, mean, sweep, unit


def vector(a, b):
    return unit((a, b) + (0,) * 138)


class VoiceProbe(unittest.TestCase):
    def setUp(self):
        self.cases = {0: ("a", 1, None), 1: ("a", 0, None),
                      2: ("b", 1, None), 3: ("b", 0, None)}
        self.hits = {0: [(4, vector(1, 0))], 1: [(1, vector(0, 1))],
                     2: [(4, vector(1, 0))], 3: [(5, vector(0, 1))]}

    def test_no_threshold_adjustment_on_held_out_voice(self):
        first = evaluate(self.hits, self.cases, {"a"}, {"b"})
        self.assertEqual(first["margin"]["removed"], 0)
        self.assertEqual(first["projection"]["removed"], 1)
        self.assertEqual(first["projection"]["lost"], 0)
        self.hits[2] = [(0, vector(0, 1))]
        second = evaluate(self.hits, self.cases, {"a"}, {"b"})
        for method in ("margin", "projection"):
            self.assertEqual(first[method]["threshold"], second[method]["threshold"])
            self.assertEqual(second[method]["lost"], 1)

    def test_fixed_limits_are_inclusive(self):
        self.assertEqual(sweep(self.hits, self.cases)[1], {0: 0, 1: 1, 2: 0, 3: 0})
        self.assertEqual(sweep(self.hits, self.cases)[4], {0: 1, 1: 1, 2: 1, 3: 0})

    def test_reject_overlap_empty_and_bad_shape(self):
        with self.assertRaises(ValueError):
            evaluate(self.hits, self.cases, {"a", "b"}, {"b"})
        self.hits[1] = []
        with self.assertRaises(ValueError):
            evaluate(self.hits, self.cases, {"a"}, {"b"})
        for bad in ([], [(0,)], [vector(1, 0), (2,)]):
            with self.assertRaises(ValueError):
                mean(bad)
        for value in (float("nan"), float("inf"), 0):
            with self.assertRaises(ValueError):
                vector(0, value)

    def test_event_alignment_and_incomplete_trace(self):
        event = dict(keyword_id=1, slot=1, end_sample=720)
        prefix = (b"bytes=1440 events=1 cpu_ns=1\nR1_PATH 1479 0 1 2 3 10 5\n"
                  b"R1_WU 4 3 5\n")
        complete = prefix + b"R1_FEATURE" + b" 1" * 140 + b"\n"
        run = SimpleNamespace(stderr=complete, stdout=json.dumps(event).encode())
        margin, x = feature(run, bytes(1440))
        self.assertEqual(margin, 5)
        self.assertAlmostEqual(sum(v*v for v in x), 1)
        for bad in (prefix, prefix + b"R1_FEATURE\n", complete + b"R1_FEATURE\n"):
            run.stderr = bad
            with self.assertRaises(ValueError):
                feature(run, bytes(1440))
        run.stderr = complete
        run.stdout = json.dumps(dict(event, end_sample=719)).encode()
        with self.assertRaises(ValueError):
            feature(run, bytes(1440))
