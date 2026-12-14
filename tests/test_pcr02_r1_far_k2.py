import unittest
from tools.codex_assets.pcr02_r1_far_k2 import crop, summarize, trace, X, W


class FarK2(unittest.TestCase):
    def test_first_wo_search_and_paired_losses(self):
        rows = [{0: 10, X: 0, W: 0, 1164: 1} for _ in range(30)]
        for j in (0, 5, 18):
            rows[j][X] = 11
        rows[3][W] = rows[11][W] = 9.9
        rows[6][W] = 8
        rows[24][W] = 11
        outcome = trace(rows, 0, 13000)
        self.assertEqual(outcome["first_wo_gap"], 2)
        self.assertEqual(outcome["middle_xiao"], dict(xiao_gap=11, blank_lead=-10,
                                                     rival=1164, rival_lead=-1))
        self.assertEqual(outcome["final_wo"]["rival_lead"], 10)
        modes = dict(room_motor=dict(hit=False, **outcome), direct_motor=dict(hit=True),
                     room=dict(hit=False))
        result = summarize([dict(verdict="accepted", source=8, conditions=modes)])
        self.assertEqual(result["accepted"]["miss_XXXW"], 1)
        self.assertEqual(result["8"]["direct_motor_to_far_lost"], 1)
        self.assertNotIn("room_to_far_lost", result["all"])

    def test_crop_preserves_context_and_grid(self):
        data = bytes(range(256))*1200
        a, b = 100123, 105123
        pcm, target = crop(data, a, b, bytes(10000))
        _, start, end = target
        self.assertEqual((a-start)%1920, 0)
        self.assertEqual(pcm[:2*start], data[2*(a-start):2*a])
        self.assertEqual(pcm[2*start:2*end], bytes(10000))
        self.assertEqual(pcm[2*end:], data[b*2:b*2+32000])
        with self.assertRaises(ValueError):
            crop(data, a, b, bytes(9998))

    def test_trace_collapses_before_crop_and_checks_both_gaps(self):
        rows = [{0: 10, X: 0, W: 0} for _ in range(30)]
        for j, k in [(0, X), (1, X), (3, X), (7, W), (19, W)]:
            rows[j][k] = 11
        rows[13][X] = rows[17][X] = 9.9
        rows[14][X] = 7
        row = trace(rows, 720, 10000)
        self.assertEqual(row["shape"], "XWW")
        self.assertEqual(row["best_blank_gap"], 3)
        rows[14][X] = 11
        self.assertEqual(trace(rows, 720, 10000)["shape"], "XWXW")
        rows[14][X] = 0
        rows[19][W] = 0
        rows[12][W] = 11
        self.assertIsNone(trace(rows, 720, 10000)["best_blank_gap"])
