import json
import subprocess
import unittest

from tools.codex_assets.pcr02_r1_wu import flags, margins


def example(word=1, wu=b"R1_WU 9.5 5 9", wo=10):
    hit = dict(keyword_id=word, slot=2-word, end_sample=720)
    path = f"R1_PATH 1600 0 1 2 3 {wo} 9.8".encode()
    return subprocess.CompletedProcess([], 0, json.dumps(hit).encode(),
                                       b"\n".join((path, wu, b"bytes=1440 events=1 ")))


class WuPair(unittest.TestCase):
    def test_competitors_hidden_by_stronger_other(self):
        delta, = margins(example(), bytes(1440))
        self.assertEqual(delta, [0.5, 5, 1])
        self.assertTrue(flags(delta)["both1"])
        self.assertFalse(flags([1.00001, 0, 1])["both1"])
        self.assertFalse(flags([1, 0, 1.00001])["both1"])
        self.assertFalse(flags([5, 0, 5])["both1"])
        self.assertTrue(flags([5, 0, 5])["surname4"])

    def test_excludes_k2(self):
        self.assertEqual(list(margins(example(word=2), bytes(1440))), [])

    def test_rejects_missing_invalid_and_misaligned_scores(self):
        for row in (b"", b"R1_WU 1 2", b"R1_WU 1 2 nan", b"R1_WU 1 2 3\nR1_WU 1 2 3"):
            with self.assertRaises(ValueError):
                list(margins(example(wu=row), bytes(1440)))
        with self.assertRaises(ValueError):
            list(margins(example(wo=9), bytes(1440)))
