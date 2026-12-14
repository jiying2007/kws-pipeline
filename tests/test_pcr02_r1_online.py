"""Reject incomplete or substituted online-head audit evidence."""
from subprocess import CompletedProcess
import unittest

from tools.codex_assets.pcr02_r1_online import inspect


class Audit(unittest.TestCase):
    def inspect(self, rows, audit=True):
        output = b'{"keyword_id":2,"slot":0,"end_sample":720}\n'
        stderr = b"R1_BOUNDS 2 0 0\nbytes=2400 events=1 model=a pack=b cpu_ns=700\n" + rows
        return inspect(CompletedProcess([], 0, output, stderr), bytes(2400), audit)

    def test_complete(self):
        _, cpu, counts = self.inspect(b"R1_AUDIT 2093 3 0\nR1_AUDIT 0 3 0\n")
        self.assertEqual(cpu, 700)
        self.assertEqual(counts, {3: 2})

    def test_bad_evidence(self):
        row = b"R1_AUDIT 2093 1 0\n"
        for bad in (b"", row, row*3, row+b"R1_AUDIT 0 2596 1\n",
                    row+b"R1_AUDIT 2601 1 0\n", row+b"R1_AUDIT 0 0 0\n"):
            with self.assertRaises(ValueError):
                self.inspect(bad)
        with self.assertRaises(ValueError):
            self.inspect(row*2, False)
