import unittest
from tools.codex_assets import pcr02_r1_neighbors as n


class NeighborTest(unittest.TestCase):
    def setUp(self):
        self.clips = [(1, b"ab"*701), (2, b"cd"*613), (0, b"ef"*521)]

    def test_equal_length_replacement_preserves_target_clock(self):
        for phase in (0, 1, 479):
            raw, start, stop = n.window(self.clips, 1, phase, True, True)
            self.assertEqual(start % 480, (701+phase) % 480)
            for left, right in ((False, True), (True, False), (False, False)):
                pcm, a, b = n.window(self.clips, 1, phase, left, right)
                self.assertEqual((a, b, len(pcm)), (start, stop, len(raw)))
                self.assertEqual(pcm[a*2:b*2], self.clips[1][1])
                self.assertEqual(any(pcm[:a*2]), left)
                self.assertEqual(any(pcm[b*2:]), right)

    def test_wrong_words_duplicates_and_cross_boundary(self):
        regions = [(55, 1, 0, 100), (56, 2, 100, 200), (57, 0, 200, 300)]
        old = [(1, 80, 110, 120)]
        new = old + [(2, 100, 210, 220), (1, 200, 250, 260)]
        totals, delta = n.classify([old, new], regions)
        self.assertEqual(totals["crossing_added"], 1)
        self.assertEqual(totals["candidate_hit"], 2)
        self.assertEqual(totals["candidate_negative_trigger"], 1)
        self.assertEqual(delta[0], (56, 2, "miss", "hit"))
        self.assertEqual(n.classify([new, new + [new[1]]], regions)[0]["candidate_wrong_or_multiple"], 1)

    def test_transfer_keeps_middle_clock_and_changes_one_source(self):
        clips = [(i % 3, bytes([i, 0])*(500+i)) for i in range(64)]
        origin = sum(len(p)//2 for _, p in clips[:56])
        jobs = list(n.transfer(clips))
        self.assertEqual(len(jobs), 378)
        for group, (source, ms), pcm, ((i, label, start, stop),) in jobs:
            prefix = group.startswith("prefix")
            prev = source if prefix else 55
            self.assertNotEqual((prev, i), (55, 56))
            self.assertEqual(i, 56 if prefix else source)
            self.assertEqual(start % 480, (origin+ms*16) % 480)
            self.assertTrue(pcm[:2*start].endswith(clips[prev][1]))
            self.assertEqual((label, pcm[2*start:2*stop]), clips[i])
            self.assertEqual(pcm[2*stop:], clips[57][1])

    def test_streams_never_pad_between_sources(self):
        trials = list(n.streams(self.clips))
        self.assertEqual(len(trials), 42)
        for group, trial, data, regions in trials:
            self.assertEqual(sorted(r[0] for r in regions), [0, 1, 2])
            offset = trial*16 if group == "ordered" else 0
            for i, label, a, b in regions:
                self.assertEqual(offset, a)
                self.assertEqual((label, data[2*a:2*b]), self.clips[i])
                offset = b
            self.assertEqual(offset*2, len(data))
