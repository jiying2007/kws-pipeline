import unittest

from tools.codex_assets.pcr02_r1_stall import check, recovery_delays


class StallAudit(unittest.TestCase):
    def test_callback_floor_includes_block_delivery_and_stall(self):
        stats = dict(frames=1300, max_event_ns=443000000, max_finish_ns=770000000)
        row = (b"recovery resume_ns=100000 sample=770640 hit_seq=1204 hit_ns=7900000 "
               b"hit_cpu_ns=7000000 caught_seq=1214 caught_ns=14000000 caught_cpu_ns=13000000")
        result = recovery_delays(row, 1195, stats)
        self.assertEqual(result["block_wait_ns"], 35000000)
        self.assertEqual(result["stall_penalty_ns"], 400000000)
        self.assertEqual(result["excess_ns"], 8000000)
        self.assertEqual(result["callback_delay_ns"], 443000000)
        early = row.replace(b"1214", b"1158").replace(b"7900000", b"1840000000")
        early = early.replace(b"7000000", b"30000000")
        result = recovery_delays(early, 1139, stats)
        self.assertEqual(result["stall_penalty_ns"], 0)
        self.assertEqual(result["floor_ns"], 35000000)
        for bad in (row+b" extra", row.replace(b"1214", b"1215"),
                    row.replace(b"7000000", b"9000000"), row.replace(b"1204", b"1203"),
                    row.replace(b"7900000", b"7900001")):
            with self.assertRaises(ValueError):
                recovery_delays(bad, 1195, stats)

    def record(self, cap):
        failed = cap == 16
        return ((b"reset\n" if failed else b"full\n") +
                (f"paced frames=1300 consumed={1284 if failed else 1300} "
                 f"dropped={16 if failed else 0} resets={int(failed)} high={min(19, cap)} "
                 "events=1 producer_late=0 slow=0 completion_late=1 max_jitter_ns=0 "
                 "max_wait_ns=760000000 max_feed_ns=100 max_thread_ns=100 "
                 "max_finish_ns=760000100 max_event_ns=500 elapsed_ns=52000000100 "
                 "cpu_ns=150000 peak_rss_kib=3000\n"
                 "paced_metrics model=m pack=p feed_cpu_ns=100000 cpu_over=0 "
                 "feed_over=0 queue_over=1 jitter_over=0\n"
                 f"stall cap={cap} seq=1139 count=19 ring_bytes={1304*cap}\n"
                 f"result={3 if failed else 0}\n").encode())

    def audit(self, data, cap):
        return check(data, cap, 1139, b"full\n", b"reset\n" if cap == 16 else b"full\n",
                     ("m", "p"))

    def test_expected_loss_still_fails_continuity(self):
        result = self.audit(self.record(16), 16)
        self.assertEqual(result["result"], 3)
        self.assertFalse(result["continuous"])
        self.assertFalse(result["exact_full_stream"])
        self.assertTrue(self.audit(self.record(20), 20)["exact_full_stream"])

    def test_reject_wrong_generation_or_missing_stall(self):
        for cap in (16, 20):
            data = self.record(cap)
            for before, after in ((b"1139", b"1195"), (b"count=19", b"count=18"),
                                  (b"760000000", b"759999999"), (b"model=m", b"model=z"),
                                  (b"resets=", b"resets=1"), (b"high=", b"high=3")):
                with self.subTest(before=before, cap=cap), self.assertRaises(ValueError):
                    self.audit(data.replace(before, after), cap)
            for bad in (data[:-1], data+data, b"wrong\n"+data):
                with self.assertRaises(ValueError):
                    self.audit(bad, cap)
