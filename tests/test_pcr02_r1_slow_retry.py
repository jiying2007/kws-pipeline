"""Validate trace structure separately from measured CPU costs."""
import unittest

from tools.codex_assets.pcr02_r1_slow_retry import guarded_summary, paced_summary, parse


class RetryTrace(unittest.TestCase):
    def test_paced_accounting(self):
        lines = ("RETRY 64560 64640 1 2 25200 1 300.8 22.3\n"
                 "HIT 2 99840\nHIT 1 131200\n"
                 "RETRY 201360 201600 1 2 25200 1 308.4 19.2\n"
                 "WORK 45 4 33000000 15000000\n"
                 "END 211200 439 2 2 0 2 2 0 108944\n"
                 "PACE 330 2900000000 33000000 50000000 52000000 0 4 5320\n")
        report = paced_summary(lines)
        self.assertEqual(report["work_late"], 4)
        self.assertEqual(report["peak_ms"], 33)
        timed = lines.replace("WORK", "SLOW 83 1 0 2000000 31000000 50000000\nWORK")
        self.assertEqual(paced_summary(timed)["slowest"]["start_ms"], 2)
        for payload in (lines, timed):
            envelope = "21.00 10\n" + payload + "EXIT=0\n34.55 20\nSTABLE\n"
            self.assertEqual(guarded_summary(envelope)["guarded_elapsed_s"], 13.55)
            for bad in (envelope.replace("STABLE", ""), envelope.replace("EXIT=0", "EXIT=1"),
                        envelope.replace("34.55", "0.1"), envelope.replace("21.00", "nan")):
                with self.assertRaises(ValueError):
                    guarded_summary(bad)
        for bad in ("83 0 0 2000000", "83 1 5 2000000", "330 1 0 2000000", "83 1 0 2000001"):
            with self.assertRaisesRegex(ValueError, "slowest block"):
                paced_summary(timed.replace("83 1 0 2000000", bad))
        for bad in ("", lines.replace("45 4 ", "45 5 "), lines.replace("99840", "99200"),
                    lines.replace("25200", "24720"), lines.replace("64560", "64080"),
                    lines.replace("52000000", "40000000"), lines.replace("330 ", "329 "),
                    lines.replace("0 4 5320", "1 4 5320"), lines.replace("201600", "202240")):
            with self.assertRaises(ValueError):
                paced_summary(bad)

    trace = ("RETRY 64560 64640 1 2 25200 1 14.8 1.1\n"
             "END 90240 187 0 1 0 1 1 0 108944\n")

    def test_separate_candidate(self):
        proposals, costs = parse(self.trace, 90240, [])
        self.assertEqual(proposals, [(2, 64640)])
        self.assertEqual(costs, [(14.8, 1.1)])
        self.assertEqual(parse("END 64559 133 0 1 0 0 0 1 108944", 64559, []), ([], []))

    def test_reject_invalid_runs(self):
        for bad in ("", self.trace.replace("64560", "64561"),
                    self.trace.replace("64640", "64641"), self.trace.replace("25200", "16000"),
                    self.trace.replace("14.8", "nan"), self.trace.replace("1.1", "20.0"),
                    self.trace.replace("187", "188"), self.trace.replace("1 0 1 1", "1 1 1 1")):
            with self.assertRaises(ValueError):
                parse(bad, 90240, [])
        with self.assertRaises(ValueError):
            parse(self.trace, 90240, [(2, 64640)])
