import unittest
from hashlib import sha256

from tools.codex_assets.pcr02_r1_paced_board import (
    arrivals_before_finish, console, cost_groups, lateness, observation, record,
)


class BoardConsole(unittest.TestCase):
    def test_arrival_bound_includes_jitter_and_clips_at_eof(self):
        stats = dict(frames=5332, max_jitter_ns=50326839)
        self.assertEqual(arrivals_before_finish(1139, 778481005, stats), 18)
        self.assertEqual(arrivals_before_finish(5330, 778481005, stats), 1)
        self.assertEqual(arrivals_before_finish(5331, 778481005, stats), 0)
        self.assertEqual(arrivals_before_finish(0, 90326839, stats), 0)
        self.assertEqual(arrivals_before_finish(0, 90326840, stats), 1)

    def test_overflow_remains_failure_even_with_matching_hashes(self):
        data = (b"paced frames=18 consumed=2 dropped=16 resets=1 high=16 events=0 "
                b"producer_late=0 slow=1 completion_late=1 max_jitter_ns=0 max_wait_ns=1 "
                b"max_feed_ns=700000000 max_thread_ns=1 max_finish_ns=700000000 "
                b"max_event_ns=0 elapsed_ns=720000000 cpu_ns=2 peak_rss_kib=1\n"
                b"paced_metrics model=m\nswitches 1 0 0\nresult=3\n")
        def read(blob):
            return record(blob, ["a", "b", sha256(blob).hexdigest()], ("a", "b"), False, late=True)
        with self.assertRaisesRegex(ValueError, "Paced overflow.*dropped=16 resets=1"):
            read(data)
        for bad in (b"frames=17", b"high=15", b"resets=0", b"dropped=0"):
            key = bad.split(b"=")[0] + b"="
            original, = [field for field in data.split() if field.startswith(key)]
            with self.assertRaisesRegex(ValueError, "Inconsistent overflow"):
                read(data.replace(original, bad))

    def test_late_chain_and_thread_counters(self):
        lines = [b"switches 3 1 1",
                 b"late 1 0 0 78000000 9000000 0 2 0 0",
                 b"late 2 1000000 37000000 7000000 7000000 0 0 0 0",
                 b"late 4 35000000 0 9000000 8000000 1 1 2 0"]
        stats = dict(frames=6, completion_late=3, max_jitter_ns=35000000,
                     max_wait_ns=37000000, max_feed_ns=78000000,
                     max_thread_ns=9000000, max_finish_ns=78000000)
        worker = dict(cpu_over=0, feed_over=1, queue_over=1, jitter_over=1)
        def check(rows):
            return lateness(rows, stats, worker)
        result = check(lines)
        self.assertEqual(result["previous_busy"], 1)
        self.assertEqual(result["longest_run"], 2)
        self.assertEqual(result["late_involuntary"], 2)
        self.assertEqual(result["slow_involuntary"], 1)
        for bad in (lines[:-1], lines + lines[-1:], [b"switches 1 1 1"] + lines[1:],
                    [lines[0], lines[1], lines[1], lines[3]],
                    [lines[0], lines[1], lines[2].replace(b"37000000", b"36000000"), lines[3]]):
            with self.assertRaises(ValueError):
                check(bad)

    def test_zero_late_record(self):
        data = b"{}\npaced frames=5\npaced_metrics model=m\nswitches 1 0 0\nresult=0\n"
        _, rows = record(data, ["a", "b", sha256(data).hexdigest()], ("a", "b"), False, late=True)
        stats = dict(frames=5, completion_late=0, max_finish_ns=40000000)
        worker = dict(cpu_over=0, feed_over=0, queue_over=0, jitter_over=0)
        self.assertEqual(lateness(rows, stats, worker)["longest_run"], 0)
        with self.assertRaises(ValueError):
            lateness([b"switches 6 0 0"], stats, worker)

    def setUp(self):
        self.records = [
            b"a" * 64 + b"  /tmp/test.01/paced",
            b"b" * 64 + b"  /tmp/test.01/dev.pcm",
            b'{"keyword_id":2}',
            b"5332+0 records out",
            b"paced frames=5332",
            b"paced_metrics model=m",
            b"result=0",
        ]

    def parse(self, lines):
        return console(b"\r\n".join(lines)+b"\r\n", "a"*64, "b"*64)

    def test_terminal_and_dd_output(self):
        result = self.parse(self.records)
        self.assertEqual(result.stdout, self.records[2]+b"\n")
        self.assertEqual(result.stderr, b"paced frames=5332\npaced_metrics model=m\n")

    def test_incomplete_duplicate_or_nonzero(self):
        for index in (0, 1, 2, 4, 5, 6):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.parse(self.records[:index] + self.records[index+1:])
        for lines in (self.records * 2, self.records[:-1] + [b"result=3"],
                      self.records + [b"result=0"], list(reversed(self.records))):
            with self.assertRaises(ValueError):
                self.parse(lines)

    def test_mismatched_inputs(self):
        for index, old, new in ((0, b"aaa", b"bbb"), (1, b"bbb", b"aaa"),
                                (0, b"test.01", b"test.02"), (1, b"dev.pcm", b"other")):
            rows = self.records.copy()
            rows[index] = rows[index].replace(old, new)
            with self.assertRaises(ValueError):
                self.parse(rows)

    def test_record_requires_closed_success_and_bound_artifacts(self):
        data = b'{"keyword_id":2}\npaced frames=2\npaced_metrics model=m\nresult=0\n'
        def read(blob, digest):
            return record(blob, ["a", "b", digest], ("a", "b"), False)
        result, extra = read(data, sha256(data).hexdigest())
        self.assertIsNone(extra)
        self.assertEqual(result.stdout, b'{"keyword_id":2}\n')
        self.assertEqual(result.stderr, b"paced frames=2\npaced_metrics model=m\n")
        with self.assertRaises(ValueError):
            read(data, "wrong")
        for blob in (data[:-1], data + data, data.replace(b"result=0", b"result=3")):
            with self.assertRaises(ValueError):
                read(blob, sha256(blob).hexdigest())

    def test_observer_coverage(self):
        line = (b"repeat samples=3200 frames=6 saved=1 scored=1 expired=0 cancelled=0 "
                b"overlaps=0 unavailable=0 state=31632 last_score=0.94 last_margin=-3")
        data = b'{}\npaced frames=5\npaced_metrics model=m\n' + line + b"\nresult=0\n"
        result, summary = record(data, ["a", "b", sha256(data).hexdigest()], ("a", "b"), True)
        self.assertEqual(result.stderr, b"paced frames=5\npaced_metrics model=m\n")
        self.assertEqual(observation(summary, 3200)["scored"], 1)
        for bad in (line + b" frames=6", line.replace(b"0.94", b"nan"),
                    line.replace(b"saved=1", b"saved=0"), line.replace(b"frames=6", b"frames=7")):
            with self.assertRaises(ValueError):
                observation(bad, 3200)

    def test_spectral_cost_totals_and_overlap(self):
        lines = [
            b"cost group=active blocks=1 windows=2 late=1 slow=0 cpu_ns=10 max_cpu_ns=10 max_finish_ns=40000001",
            b"cost group=following blocks=1 windows=0 late=0 slow=0 cpu_ns=5 max_cpu_ns=5 max_finish_ns=40000000",
            b"cost group=other blocks=2 windows=0 late=1 slow=1 cpu_ns=12 max_cpu_ns=8 max_finish_ns=41000000",
        ]
        stats = dict(consumed=4, completion_late=2, slow=1, max_thread_ns=10, max_finish_ns=41000000)
        def check(rows):
            return cost_groups(rows, stats, dict(feed_cpu_ns=27), dict(saved=1, scored=1))
        self.assertEqual(check(lines)["following"]["late"], 0)
        for broken in (lines[:2], lines[::-1], lines + lines):
            with self.assertRaises(ValueError):
                check(broken)
        for old, new in ((b"windows=2", b"windows=1"), (b"late=1", b"late=0"),
                         (b"cpu_ns=10", b"cpu_ns=9"), (b"blocks=1", b"blocks=2"),
                         (b"40000001", b"40000000"), (b"slow=0", b"slow=0 late=1")):
            with self.assertRaises(ValueError):
                check([lines[0].replace(old, new)] + lines[1:])

    def test_cost_record_opt_in(self):
        data = (b"{}\npaced frames=2\npaced_metrics model=m\nrepeat samples=1280\n"
                b"cost group=active\ncost group=following\ncost group=other\nresult=0\n")
        hashes = ["a", "b", sha256(data).hexdigest()]
        result, line = record(data, hashes, ("a", "b"), True, True)
        self.assertEqual(line, b"repeat samples=1280\n")
        self.assertEqual(result.stderr, b"paced frames=2\npaced_metrics model=m\n")
        with self.assertRaises(ValueError):
            record(data, hashes, ("a", "b"), True)
