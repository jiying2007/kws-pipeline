import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_crossing as crossing


class CrossingTest(unittest.TestCase):
    def test_controls_use_same_cut_and_start_phase_as_join(self):
        clips = [(0, b"ab"*1401), (2, b"xy"*3300)]
        rows = dict(crossing.controls(clips, ["窝小窝", "小窝小窝"], 20))
        self.assertEqual(set(rows), {"left", "right", "cut_only", "窝小窝"})
        seam = len(rows["left"])-16000
        self.assertEqual(seam//2 % 480, 320)
        self.assertEqual(rows["窝小窝"][:seam], rows["left"][:seam])
        self.assertEqual(rows["窝小窝"][seam:], rows["cut_only"][640:])
        self.assertEqual(len(rows["cut_only"]), len(rows["right"]))

    def test_sweep_requires_complete_pairs(self):
        with self.assertRaisesRegex(ValueError, "Cartesian"):
            crossing.sweep(None, [(0, bytes(4000)), (2, bytes(6000))], 0, True)

    def test_masks_keep_clock_and_exclude_neighbor(self):
        before, left, right, after = b"aa"*36011, b"bb"*5000, b"cc"*6000, b"dd"*1000
        audio = before+left+right+after
        rows = list(crossing.probes(audio, 36011, 41011, 47011))
        self.assertEqual(len(rows), 13)
        origin = rows[0][1]
        self.assertEqual(origin % 1920, 0)
        data = {key: x for key, _, x in rows}
        self.assertEqual(data["original"], audio[2*origin:])
        self.assertEqual(data["mute_right"], before[2*origin:]+left+bytes(len(right))+after)
        self.assertEqual(data["pair"], bytes(len(before)-2*origin)+left+right+bytes(len(after)))
        self.assertEqual(data["gap240"], before[2*origin:]+left+bytes(7680)+right+after)
        with self.assertRaises(ValueError):
            list(crossing.probes(audio, 36011, 36011, 47011))

    def test_gap_and_truncation(self):
        clips = [(0, b"ab"*1001), (2, b"cd"*4800), (1, b"ef"*1600)]
        for phase in (0, 10, 20):
            rows = list(crossing.pairs(clips, phase))
            self.assertEqual(len(rows), 8)
            for i, j, gap, mode, pcm, seam, start in rows:
                self.assertEqual((i, j), (0, 1))
                self.assertEqual(start % 480, phase*16)
                self.assertEqual(start-seam, 16*gap)
                self.assertTrue(pcm[:2*seam].endswith(clips[0][1]))
                self.assertEqual(pcm[2*seam:2*start], bytes(32*gap))
                cut = crossing.quiet_cut(clips[1][1]) if mode == "cut" else 9600
                self.assertEqual(pcm[2*start:], clips[1][1][:cut]+bytes(25600-cut))

    def test_late_delivery_alone_is_not_crossing(self):
        event = (2, 40, 200, 300)
        row = crossing.classify([event], 100, 200)
        self.assertEqual(row["crossing"], 0)
        self.assertEqual(row["single_k2"], 1)
        self.assertEqual(row["right_k2"], 0)
        row = crossing.classify([(2, 99, 201, 300), (1, 200, 230, 300)], 100, 200)
        self.assertEqual((row["crossing"], row["multiple"], row["k1"]), (1, 1, 1))
        self.assertEqual(crossing.classify([(2, 200, 220, 300)], 100, 200)["right_k2"], 1)

    def test_missing_local_reproduction_fails(self):
        job = ("shuffled", 30, bytes(8000), [(0, 0, 0, 2000), (1, 2, 2000, 4000)])
        with patch.object(crossing.neighbors.tail, "decode", side_effect=[[(2, 100, 2500, 2800)], []]):
            with self.assertRaisesRegex(ValueError, "reproduce"):
                crossing.inspect_stream(None, job)

    def test_shifted_terminal_and_duplicate_do_not_count_as_exact_bounds(self):
        row = dict(word=2, offset=[-600, 720, 960], right_samples=5000, crosses=True,
                   same_next=True, target=2, next_events=[],
                   variants={"cut": [(2, -600, 1200, 1600)],
                             "pair": [(2, -600, 720, 960), (2, 600, 1680, 1920)]})
        counts = crossing.summarize([row])
        self.assertEqual(counts["cut_within120"], 1)
        self.assertEqual(counts["cut_same_bounds"], 0)
        self.assertEqual(counts["pair_within120"], 0)
