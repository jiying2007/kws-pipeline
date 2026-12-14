import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_wu_pause as audit


class PauseTests(unittest.TestCase):
    def test_unique_reference_without_labels(self):
        lengths = audit.reference_lengths([(None, b"ab", b"ab"), (None, b"abcd", b"ab")])
        self.assertEqual(list(lengths.values()), [1, 2])
        self.assertEqual(audit.outcome(0, [1]), "K1")
        self.assertEqual(audit.outcome(1, [1, 1]), "other")

    def test_only_lead_is_muted(self):
        raw = bytes(range(100))
        with patch.object(audit.human, "edges", return_value=(10, 90)), patch.object(
                audit.human, "quiet_cut", return_value=32) as cut:
            rows = list(audit.variants(raw, (0, 479), (0, 120)))
        cut.assert_called_once_with(raw[10:90])
        self.assertEqual(len(rows), 4)
        for gap, offset, intact, muted in rows:
            start = offset * 2
            self.assertEqual(intact, bytes(start) + raw[:42] + bytes(gap * 32) + raw[42:] + bytes(16000))
            self.assertEqual(muted, bytes(start + 10) + intact[start + 10:])

    def test_no_lead(self):
        pcm = b"ab" * 1600
        _, _, intact, muted = next(audit.variants(pcm, [0], [0]))
        self.assertEqual(intact, muted)
        self.assertEqual(intact, pcm + bytes(16000))

    def test_extra_and_wrong_events_do_not_pass(self):
        self.assertEqual(audit.classify(1, [(1, 640), (1, 1280)]), "other")
        self.assertEqual(audit.classify(2, [(1, 640)]), "other")
        self.assertEqual(audit.classify(0, [(2, 640)]), "other")
        self.assertEqual(audit.classify(0, [(1, 640)]), "K1")
        self.assertEqual(audit.classify(1, []), "miss")
        self.assertEqual(audit.classify(2, [(2, 640)]), "hit")
