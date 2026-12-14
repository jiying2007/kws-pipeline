"""Clock and continuity checks for standalone replay."""
import subprocess
import unittest

from tools.codex_assets.pcr02_r1_paced import metrics, verify


class PacedStats(unittest.TestCase):
    def setUp(self):
        self.stats = (b"paced frames=2 consumed=2 dropped=0 resets=0 high=1 events=1"
                      b" producer_late=0 slow=1 completion_late=1 max_jitter_ns=30"
                      b" max_wait_ns=100 max_feed_ns=50000000 max_thread_ns=1000000"
                      b" max_finish_ns=50000130 max_event_ns=30000000"
                      b" elapsed_ns=90000000 cpu_ns=2000000 peak_rss_kib=3200")
        self.events = b'{"keyword_id":1}\n'

    def check(self, stats, code=0, output=None):
        run = subprocess.CompletedProcess([], code, self.events if output is None else output, stats)
        return verify(run, self.events, 2)

    def test_late_is_not_loss(self):
        self.assertEqual(self.check(self.stats)["slow"], 1)

    def test_worker_metrics_and_identity(self):
        stats = self.check(self.stats)
        line = (b"paced_metrics model=m pack=p feed_cpu_ns=1900000 cpu_over=0"
                b" feed_over=1 queue_over=0 jitter_over=0")
        def parse(row):
            result = subprocess.CompletedProcess([], 0, self.events, self.stats+b"\n"+row)
            return metrics(result, stats, ("m", "p"))
        self.assertEqual(parse(line)["feed_over"], 1)
        for bad in (line.replace(b"model=m", b"model=n"), line.replace(b"pack=p", b"pack=q"),
                    line.replace(b"1900000", b"2000001"), line.replace(b"1900000", b"0"),
                    line.replace(b"queue_over=0", b"queue_over=1"), line+b" feed_over=1",
                    line.replace(b"feed_over=1 queue_over=0", b"feed_over=0 queue_over=1"),
                    line+b"\n"+line, b""):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_continuity_and_clock(self):
        for field, value in ((b"resets=0", b"resets=1"), (b"consumed=2", b"consumed=1"),
                             (b"high=1 ", b"high=17 "), (b"dropped=0", b"dropped=16"),
                             (b"elapsed_ns=90000000", b"elapsed_ns=79999999"),
                             (b"completion_late=1", b"completion_late=0")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(self.stats.replace(field, value))

    def test_incomplete_or_ambiguous(self):
        for stats in (b"", self.stats + b" high=1", self.stats + b"\n" + self.stats,
                      self.stats.replace(b"events=1", b"events=0")):
            with self.assertRaises(ValueError):
                self.check(stats)
        with self.assertRaises(ValueError):
            self.check(self.stats, code=3)
        with self.assertRaises(ValueError):
            self.check(self.stats, output=b"")
