import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_feed_only as audit


class FeedOnly(unittest.TestCase):
    def test_pending_boundary(self):
        event = [(1, 640)]
        self.assertEqual(audit.check(231, "cut", 640, event, []), 1)
        self.assertEqual(audit.check(602, "cut", 640, event, event), 0)
        for index, finite, live in ((231, event, event), (602, event, []),
                                    (231, [(2, 640)], []), (231, [(1, 639)], [])):
            with self.assertRaises(ValueError):
                audit.check(index, "cut", 640, finite, live)

    def test_complete_window_cannot_lose_the_second_word(self):
        for events in ([], [(1, 640)]):
            with self.assertRaises(ValueError):
                audit.check(115, "full", 640, events, events)
        self.assertEqual(audit.check(115, "full", 640, [(2, 640)], [(2, 640)]), 0)

    def test_fragmentation_checks_boundaries_not_just_word(self):
        event = (b"event", [(2, 1280)], [b"bounds"])
        for other in ((b"event", [(2, 640)], [b"bounds"]), (b"event", [(2, 1280)], [])):
            with patch.object(audit, "observe", side_effect=[event, other]):
                with self.assertRaisesRegex(ValueError, "fragmentation"):
                    audit.compare([], b"pcm")
