"""Recovery requires correct active generation, timing and segment-relative events."""
import unittest

from tools.codex_assets import pcr02_r1_slow_queue as queue


class SlowQueue(unittest.TestCase):
    def setUp(self):
        self.primary = b'{"keyword_id":2}\n{"keyword_id":1}\n'
        model, pack = queue.soak.sdk_models()[1]
        self.record = self.primary + (
            "paced frames=330 consumed=314 dropped=16 resets=1 high=16 events=2 "
            "producer_late=0 slow=0 completion_late=1 max_jitter_ns=3000 "
            "max_wait_ns=720000000 max_feed_ns=2000000 max_thread_ns=1800000 "
            "max_finish_ns=722000000 max_event_ns=9000000 elapsed_ns=13201000000 "
            "cpu_ns=400000000 peak_rss_kib=7500\n"
            f"paced_metrics model={model} pack={pack} feed_cpu_ns=320000000 "
            "cpu_over=0 feed_over=0 queue_over=1 jitter_over=0\n"
            "candidate seq=314 base=117 stop=126480 delay_ns=1500000\n"
            "retry proposed=1 stale=1 cancelled=0\n"
            "stall cap=16 seq=100 count=18 ring_bytes=20864\nresult=3\n"
        ).encode()

    def test_dense_batch_boundary(self):
        rows = []
        for i in range(36):
            stop = 64560 + 50400*i
            rows.append(f"candidate seq={(stop-1)//640} base=0 stop={stop} delay_ns=500000\n".encode())
        model, pack = queue.soak.sdk_models()[1]
        counters = (
            "paced frames=2859 consumed=2859 dropped=0 resets=0 high=1 events=0 "
            "producer_late=0 slow=0 completion_late=0 max_jitter_ns=1000 "
            "max_wait_ns=1000 max_feed_ns=600000 max_thread_ns=550000 "
            "max_finish_ns=602000 max_event_ns=0 elapsed_ns=114361000000 "
            "cpu_ns=1400000000 peak_rss_kib=6600\n"
            f"paced_metrics model={model} pack={pack} feed_cpu_ns=1300000000 "
            "cpu_over=0 feed_over=0 queue_over=0 jitter_over=0\n"
        ).encode()
        record = b"".join(rows[:32]) + counters + b"".join(rows[32:]) + (
            b"retry proposed=36 stale=0 cancelled=0\n"
            b"stall cap=16 seq=100 count=0 ring_bytes=20864\nresult=0\n")
        self.assertEqual(queue.verify_dense(16, record, 0)["proposals"], 36)
        schedule = b"schedule frames 1 1200 700 641 317 0 0\n"
        measured = record.replace(b"stall cap=", schedule + b"stall cap=")
        result = queue.check_record((16, 100, 0), measured, 0, b"", "frames", True)
        self.assertEqual(result["classifier_frames"], 5791)
        self.assertEqual(result["frames_per_block"][4], 317)
        for wrong in (b"", schedule*2, schedule.replace(b"frames", b"chunks"),
                      schedule.replace(b"1200", b"1201"),
                      schedule.replace(b"641 317", b"642 316"),
                      b"schedule frames 1 1200 700 643 314 0 1\n"):
            with self.subTest(schedule=wrong), self.assertRaises(ValueError):
                queue.check_record((16, 100, 0), measured.replace(schedule, wrong),
                                   0, b"", "frames", True)
        for before, after in ((rows[31], b""), (rows[32], rows[31]), (rows[35], b""),
                              (b"base=0", b"base=1"), (b"stale=0", b"stale=1"),
                              (b"delay_ns=500000", b"delay_ns=602001"),
                              (b"consumed=2859", b"consumed=2858")):
            with self.subTest(before=before), self.assertRaises(ValueError):
                queue.verify_dense(16, record.replace(before, after), 0)

    def test_overflow(self):
        case = (16, 100, 18)
        self.assertEqual(queue.verify(case, self.record, 3, self.primary)["candidate_blocks"], [314])
        with self.assertRaises(ValueError):
            queue.verify(case, self.record, 0, self.primary)
        for before, after in ((b"base=117", b"base=0"), (b"seq=314", b"seq=100"),
                              (b"stale=1", b"stale=0"), (b"resets=1", b"resets=0"),
                              (b"model=", b"model=x"), (b"stop=126480", b"stop=64560"),
                              (b"delay_ns=1500000", b"delay_ns=723000000")):
            with self.assertRaises(ValueError):
                queue.verify(case, self.record.replace(before, after), 3, self.primary)

    def test_backlog_cannot_deliver_before_resume(self):
        data = (self.record.replace(b"consumed=314 dropped=16 resets=1", b"consumed=330 dropped=0 resets=0")
                .replace(b"candidate seq=314 base=117 stop=126480", b"candidate seq=100 base=0 stop=64560 "
                         b"delay_ns=720000001\ncandidate seq=314 base=0 stop=201360")
                .replace(b"proposed=1 stale=1", b"proposed=2 stale=0")
                .replace(b"count=18", b"count=10").replace(b"result=3", b"result=0"))
        case = (16, 100, 10)
        self.assertEqual(queue.verify(case, data, 0, self.primary)["stale"], 0)
        with self.assertRaises(ValueError):
            queue.verify(case, data.replace(b"720000001", b"399999999"), 0, self.primary)
