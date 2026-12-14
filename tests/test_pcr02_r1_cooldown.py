import unittest

from tools.codex_assets import pcr02_r1_cooldown as audit


class CooldownTest(unittest.TestCase):
    def test_no_change(self):
        empty = (b"", [], [])
        self.assertEqual(audit.compare(empty, empty), [])

    def test_previous_k2_and_on_time_dependency(self):
        bounds = [b"R1_BOUNDS 2 1 5", b"R1_BOUNDS 1 8 35"]
        old = (b"events", [(2, 3200), (1, 22400)], bounds)
        new = (b"events", [(2, 3200), (1, 17920)], bounds)
        self.assertEqual(audit.compare(old, new), [(30, 22400, 17920)])
        for bad in ((b"other", new[1], bounds), (b"events", new[1], bounds[:1]),
                    (b"events", [(2, 3200), (1, 17280)], bounds),
                    (b"events", [(2, 3200), (1, 18560)], bounds),
                    (b"events", [(2, 3200), (1, 23040)], bounds)):
            with self.assertRaises(ValueError):
                audit.compare(old, bad)

    def test_cooldown_boundary_is_inclusive(self):
        bounds = [b"R1_BOUNDS 2 1 5", b"R1_BOUNDS 1 8 41"]
        with self.assertRaisesRegex(ValueError, "outside"):
            audit.compare((b"a", [(2, 3200), (1, 24960)], bounds),
                          (b"a", [(2, 3200), (1, 20480)], bounds))

    def test_raw_and_edited_keep_k2(self):
        left = b"xy"*8000
        right = bytes(3200)+b"ab"*8000
        clips = [(2, left), (1, right), (0, bytes(1280))]
        raw = list(audit.jobs(clips, False))
        edited = list(audit.jobs(clips, True))
        self.assertEqual([k[2] for k,_ in raw], [0, 10, 20])
        for (_, _, phase), pcm in raw:
            self.assertEqual(pcm, bytes(phase*32)+left+right+bytes(16000))
        self.assertEqual(len(edited), 4)
        for (_, _, gap), pcm in edited:
            self.assertTrue(pcm.startswith(left))
            self.assertEqual(len(pcm), len(left)+len(right)-2880+32*gap+16000)

    def test_negative_replaces_only_the_second_clip(self):
        clips = [(1, b"aa"*1600), (2, b"bb"*1600)]
        negatives = [(0, b"cc"*1600)]
        cases = list(audit.jobs(clips, False, negatives))
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases[0], ((1, 0, 0), clips[1][1]+negatives[0][1]+bytes(16000)))
