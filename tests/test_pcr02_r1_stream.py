from itertools import product
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from tools.codex_assets.pcr02_r1_stream import evaluate, negative_order


class NegativePairs(unittest.TestCase):
    def test_seed_changes_context_only(self):
        original = negative_order(60)
        self.assertEqual(negative_order(2), [0, 0, 1, 1, 0])
        for seed in (0, 61, 2**32 - 1):
            order = negative_order(60, seed)
            self.assertEqual(order, negative_order(60, seed))
            self.assertNotEqual(order, original)
            self.assertEqual((order[0], order[-1]), (0, 0))
            self.assertCountEqual(zip(order, order[1:]), product(range(60), repeat=2))
        for seed in (-1, 2**32):
            with self.assertRaises(ValueError):
                negative_order(60, seed)

    def test_each_pair_once(self):
        for n in (1, 2, 3, 60):
            order = negative_order(n)
            self.assertEqual(order[0], order[-1])
            self.assertEqual(len(order), n*n+1)
            self.assertEqual(set(zip(order, order[1:])), set(product(range(n), repeat=2)))
        for n in (0, 61):
            with self.assertRaises(ValueError):
                negative_order(n)

    @patch("tools.codex_assets.pcr02_r1_stream.subprocess.run")
    def test_reject_incomplete_probe(self, run):
        clips = [(2, bytes(3200)), (1, bytes(3200)), (0, bytes(3200))]
        output = b'{"keyword_id":2,"end_sample":720}\n{"keyword_id":1,"end_sample":2160}\n'
        bounds = b"R1_BOUNDS 2 0 0\nR1_BOUNDS 1 3 3\n"
        for size, second in ((9600, 1), (9500, 1), (9600, 2)):
            result = subprocess.CompletedProcess([], 0, output, bounds+f"bytes={size} events=2 ok\n".encode())
            run.return_value = result
            clips[1] = (second, bytes(3200))
            if size == 9600 and second == 1:
                self.assertEqual(evaluate(Path("probe"), clips, True)["matched"], 2)
            else:
                with self.assertRaises(ValueError):
                    evaluate(Path("probe"), clips, True)
