import unittest

from tools.codex_assets.pcr02_r1_margin import change


class MarginTest(unittest.TestCase):
    def test_single_k1_removal_only(self):
        self.assertEqual(change([(1, 640)], []), "removed")
        self.assertEqual(change([(2, 640)], []), "other_change")
        self.assertEqual(change([(1, 640), (1, 1280)], []), "other_change")

    def test_delivery_and_word_must_match(self):
        self.assertEqual(change([], []), "quiet")
        self.assertEqual(change([(2, 640)], [(2, 640)]), "same")
        self.assertEqual(change([(1, 640)], [(1, 1280)]), "other_change")
        self.assertEqual(change([(1, 640)], [(2, 640)]), "other_change")
        self.assertEqual(change([], [(1, 640)]), "other_change")
