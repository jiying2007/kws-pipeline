import unittest
from subprocess import CompletedProcess

from tools.codex_assets import pcr02_r1_blocks as blocks


class BlockTests(unittest.TestCase):
    def test_paired_timing_order_and_coverage(self):
        stats = (f"R1_DELIVERY_COMPLETE 720\nbytes=1440 events=0 model={blocks.FOLDED} "
                 f"pack={blocks.PACK} cpu_ns=10 max_feed_ns=8 full_blocks=1 late=0 p99_bin_ms=1\n").encode()
        ref = CompletedProcess([], 0, b"", stats)
        calls = []
        def run(path, candidate):
            self.assertTrue(candidate)
            calls.append(path)
            return ref
        report = blocks.paired_timing(ref, run, ["a", "b"], 1440)
        self.assertEqual(calls, ["a", "b", "b", "a"])
        self.assertEqual([r["index"] for r in report["runs"]], [0, 1, 1, 0])
        bad = CompletedProcess([], 0, b"", stats.replace(b"full_blocks=1", b"full_blocks=2"))
        with self.assertRaises(ValueError):
            blocks.paired_timing(ref, lambda *_: bad, ["a", "b"], 1440)

    rows = [(0, 1280, 20, 15, 0, 2, 10, 0, 0, 0, 0),
            (1, 1280, 50, 40, 1, 4, 10, 2, 20, 2, 10),
            (2, 640, 20, 14, 1, 2, 5, 0, 0, 0, 0)]
    totals = (b"R1_STAGE 0 calls=8 wall_ns=25\n"
              b"R1_STAGE 1 calls=2 wall_ns=20\n"
              b"R1_STAGE 2 calls=2 wall_ns=10\n")

    def test_projection_audit(self):
        stats = (f"R1_DELIVERY_COMPLETE 720\nbytes=1440 events=0 model={blocks.FOLDED} "
                 f"pack={blocks.PACK}\n").encode()
        ref = CompletedProcess([], 0, b"", stats)
        def audit(data):
            return blocks.projections(ref, CompletedProcess([], 0, b"", data+stats), 1440)
        rows = b"R1_ZERO4 128 62\n"*4 + b"R1_ZERO4 140 0\n"
        result = audit(rows)
        self.assertEqual(result["checked_rows"], 652)
        self.assertEqual(result["skipped_groups"], [0, 0, 0, 0, 62])
        self.assertEqual(result["skipped_products"], 248*140)
        self.assertEqual(result["input_reads_rows4"], 4*62*32)
        self.assertEqual(result["input_reads_rows8"], 4*62*16)
        tail = audit(rows.replace(b"140 0", b"140 1"))
        self.assertEqual(tail["input_reads_rows4"]-result["input_reads_rows4"], 35)
        self.assertEqual(tail["input_reads_rows8"]-result["input_reads_rows8"], 18)
        for bad in (b"", rows*2, rows.replace(b"62", b"63"), rows.replace(b"140", b"128"),
                    rows.replace(b"62", b"-1")):
            with self.assertRaises(ValueError):
                audit(bad)

    def test_tail_and_totals(self):
        blocks.validate(self.rows, 3200, [1280])
        blocks.check_stages(self.rows, self.totals)
        for totals in (self.totals[:-4], self.totals*2, self.totals.replace(b"25", b"24")):
            with self.assertRaises(ValueError):
                blocks.check_stages(self.rows, totals)

    def test_drift(self):
        for col, value in enumerate((2, 1278, 39, -1, 2, 3, -1, 1, -1, 1, -1)):
            row = list(self.rows[1])
            row[col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                blocks.validate([self.rows[0], row, self.rows[2]], 3200, [1280])
        for size, ends in ((3199, [1280]), (2560, [1280]), (3200, [1280, 1279]),
                           (3200, [640]), (3200, [])):
            with self.assertRaises(ValueError):
                blocks.validate(self.rows, size, ends)

    def test_deadline_and_percentiles(self):
        rows = [list(r) for r in self.rows[:2]]
        rows[0][2] = rows[0][3] = 40000000
        rows[1][2] = 40000001
        result = blocks.summary(rows)
        self.assertEqual((result["late"], result["cpu_late"]), (1, 0))
        self.assertEqual((result["cpu_p50"], result["cpu_p99"]), (40, 40000000))
        self.assertEqual(result["mean_ns"], [10, 10, 5])
