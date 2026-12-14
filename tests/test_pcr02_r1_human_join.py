import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_human_join as j


class HumanJoinTest(unittest.TestCase):
    def test_transfer_rejects_seen_and_unreviewed_targets(self):
        known = {b"seen"}
        rows = [("development64", i, 2, bytes([i]), "accepted") for i in range(10)]
        rows.extend([("development64", 10, 2, b"seen", "accepted"),
                     ("development64", 11, 2, b"other", "rejected")])
        with patch.object(j, "reviewed", return_value=rows):
            self.assertEqual(j.transfer_targets(None, known), [bytes([i]) for i in range(10)])
            with self.assertRaises(ValueError):
                j.transfer_targets(None, set())

    def test_transfer_modes(self):
        pcm = b"ab"*4800
        rows = [(0, min(j.greeting.lp.TERMS), 0, pcm, pcm)]
        report = j.evaluate(None, rows, True, transfer=True)
        self.assertEqual(set(report["totals"]), {"raw", "tight", "right"})

    def test_active_blocks_include_guard(self):
        loud = b"\x00\x10"*160
        self.assertEqual(j.edges(bytes(960)+loud+bytes(960)), (640, 1600))
        self.assertEqual(j.edges(loud), (0, 320))
        for pcm in (b"", bytes(320), loud+b"x"):
            with self.assertRaises(ValueError):
                j.edges(pcm)

    def test_quantiles_are_distinct(self):
        names = [f"dir/{n}" for n in range(20)]
        text = {str(n): str(n % 2) for n in range(20)}
        rows = list(j.select(names, text, {"1", "0"}, 5))
        self.assertEqual(len(set(n for _,_,n in rows)), 10)
        self.assertEqual([i for term, i, _ in rows if term == "1"], list(range(5)))
        with self.assertRaises(ValueError):
            list(j.select(names, text, {"other"}, 5))

    def test_controls_preserve_anchor_and_duration(self):
        left = b"ab"*5000+bytes(3200)
        right = b"\x01\x00"*800+b"cd"*8000
        rows = {k: (pcm, seam, start) for k,pcm,seam,start in j.variants(left, right)}
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({(len(pcm), start) for pcm,_,start in rows.values()}), 1)
        raw, seam, start = rows["raw"]
        self.assertEqual(start % 1920, 0)
        self.assertTrue(raw[:2*seam].endswith(left))
        self.assertEqual(raw[2*seam:], right+bytes(16000))
        self.assertGreater(start, seam)
        self.assertEqual(rows["right"], (bytes(2*seam)+right+bytes(16000), seam, start))
        legacy = {k: pcm for k,pcm,_,_ in j.variants(left, right, zero_onset=True)}
        for key in ("raw", "right"):
            pcm = rows[key][0]
            self.assertNotEqual(pcm, legacy[key])
            self.assertEqual(legacy[key], pcm[:2*seam]+bytes(2*(start-seam))+pcm[2*start:])
        for key in rows.keys()-{"raw", "right"}:
            self.assertEqual(legacy[key], rows[key][0])
        for name, gap in (("tight", 0), ("gap120", 120), ("gap480", 480)):
            pcm, stop, pos = rows[name]
            self.assertEqual(pos-stop, 16*gap)
            self.assertEqual(pcm[2*stop:2*pos], bytes(32*gap))
            self.assertEqual(pcm[2*pos:], raw[2*start:])
        self.assertEqual(rows["cut"][0][2*start:], rows["cut_only"][0][2*start:])
        self.assertFalse(any(rows["left"][0][2*start:]))

    def test_crossing_needs_dependencies_on_both_sides(self):
        counts = j.score([(1, 90, 201, 320), (2, 110, 210, 320)], 100, 200)
        self.assertEqual((counts["cross_k1"], counts["cross_k2"]), (1, 0))
        self.assertEqual((counts["multiple"], counts["single_k2"]), (1, 0))
        self.assertEqual(j.score([(1, 90, 200, 320)], 100, 200)["cross_k1"], 0)

    def test_dry_run_does_not_replay(self):
        pcm = b"ab"*4800
        term = min(j.greeting.lp.TERMS)
        rows = [(s, term, 0, pcm, pcm) for s in range(2)]
        with patch.object(j.tail, "decode") as replay:
            result = j.evaluate(None, rows, True)
        replay.assert_not_called()
        self.assertEqual(result["totals"]["right"]["trials"], 1)
        self.assertEqual(result["totals"]["tight"]["trials"], 2)
