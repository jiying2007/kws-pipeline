from types import SimpleNamespace
import unittest

from tools.codex_assets.pcr02_r1_veto import outcome, predict


class Veto(unittest.TestCase):
    def test_report_replacements_separately(self):
        self.assertEqual(outcome([], [], False), "empty")
        self.assertEqual(outcome([], [1], False), "added")
        self.assertEqual(outcome([1], [], True), "removed")
        self.assertEqual(outcome([1], [], False), "unexpected_loss")
        self.assertEqual(outcome([1], [1], True), "missed_veto")
        self.assertEqual(outcome([1], [1], False), "unchanged")
        self.assertEqual(outcome([1], [2], True), "replaced")
        self.assertEqual(outcome([1], [2], False), "unexpected_shift")
        with self.assertRaises(ValueError):
            outcome([], [], True)

    def test_strongest_rival_at_event_only(self):
        run = SimpleNamespace(stdout=b'{"end_sample":1200}',
                              stderr=b"R1_WU 3 2 1\nR1_WU 5 5 1\n")
        self.assertFalse(predict(run, None, False))
        self.assertFalse(predict(run, (3.001,), False))
        self.assertTrue(predict(run, (3,), False))
        self.assertFalse(predict(run, (3,), True))
        run.stderr = b"R1_WU 2 3 1\nR1_WU 5 4 1\n"
        self.assertTrue(predict(run, (3,), True))
