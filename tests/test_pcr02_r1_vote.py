import unittest
from tools.codex_assets.pcr02_r1_vote import vote, match, compare


class PhaseVote(unittest.TestCase):
    def test_sources_words_and_window(self):
        a = (3200, 2, 1000, 0)
        b = (5600, 2, 1300, 160)
        self.assertEqual(vote([b, a], 2), [b])
        for c in [(5601, 2, 1300, 160), (5600, 1, 1300, 160), (5600, 2, 1300, 0)]:
            self.assertEqual(vote([a, c], 2), [])

    def test_cooldown_and_disjoint(self):
        a = (3200, 2, 1000, 0)
        overlap = (5800, 2, 3200, 160)
        early = (16000, 2, 3201, 320)
        later = (27200, 2, 17000, 0)
        self.assertEqual(vote([a, overlap, early, later], 1), [a, later])
        self.assertEqual(vote([a, overlap, early, later], 1, disjoint=True), [a, early, later])

    def test_consumption(self):
        events = [(2000, 1, 1000, 0), (2100, 1, 1100, 160),
                  (2200, 1, 1200, 320), (2300, 1, 2101, 0)]
        self.assertEqual(vote(events, 2, disjoint=True), [events[1]])
        self.assertEqual(vote(events, 3), [events[2]])

    def test_counts(self):
        targets = [(1, 0, 3000)]
        a = (3000, 1, 1000, 0)
        b = (3400, 1, 1200, 160)
        self.assertEqual(match([a, b], targets), ({0: 3000}, 1))
        counts = compare([[a], [b], []], targets)
        self.assertEqual(counts["two_later"], 1)
        self.assertEqual(counts["all_loss"], 1)
        self.assertEqual(counts["any_extra"], 0)
