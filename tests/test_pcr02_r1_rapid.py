import unittest

from tools.codex_assets.pcr02_r1_rapid import classify


class RapidScoring(unittest.TestCase):
    def test_negative_prefix_and_repeated_k1(self):
        events = [(1, 5000, 10500, 10880), (1, 12000, 16000, 16000)]
        self.assertEqual(classify(events, 10000, 20000, 1, 0), (0, 1, 1))
        self.assertEqual(classify(events, 10000, 20000, 1, 1), (1, 1, 0))
        self.assertEqual(classify(events, 10000, 20000, 0, 1), (1, 0, 1))
        self.assertEqual(classify(events, 10000, 20000, 0, 0), (0, 0, 2))

    def test_two_disjoint_hits_and_duplicate(self):
        a = (2, 1, 14800, 15000)
        b = (2, 10001, 24800, 25000)
        self.assertEqual(classify([a, b, b], 10000, 20000, 2), (1, 1, 1))

    def test_crossing_and_late_end(self):
        events = [(2, 10000, 14801, 15000), (2, 11000, 24801, 25000),
                  (2, 20001, 21000, 21120)]
        self.assertEqual(classify(events, 10000, 20000, 2), (0, 0, 3))

    def test_negative_and_switch(self):
        events = [(2, 11000, 15000, 15360), (1, 12000, 16000, 16000)]
        self.assertEqual(classify(events, 10000, 20000, 0), (0, 0, 2))
        self.assertEqual(classify(events, 10000, 20000, 1), (0, 1, 1))
        self.assertEqual(classify([], 10000, 20000, 2), (0, 0, 0))
