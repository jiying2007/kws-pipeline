import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.codex_assets.iford_word_replay import detect, cached, HISTORY, network


class WordTest(unittest.TestCase):
    def test_debounce_across_blocks(self):
        a, b, blank = [.1, .8, .1], [.1, .1, .8], [.8, .1, .1]
        self.assertEqual(detect([a, b, blank, a, a], .5)["hit_blocks"], [2])
        self.assertEqual(detect([a, a]+[b]*30, .5)["events"], [1, 2])
        self.assertEqual(detect([a, a], .9)["events"], [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "research torch required")
    def test_stream_equivalence_and_causality(self):
        import torch
        torch.manual_seed(20)
        torch.set_num_threads(1)
        with torch.no_grad():
            x = torch.randn(1, 32, HISTORY+20)
            m = network(torch).eval()
            step = cached(torch, m)
            state = torch.zeros(1, 64, HISTORY)
            parts = []
            for frame in x.split(2, 2):
                logits, state = step(frame, state)
                parts.append(logits)
            actual = torch.cat(parts, 2)[:, :, HISTORY:]
            torch.testing.assert_close(actual, m(x))
            x[:, :, -1] += 100
            torch.testing.assert_close(actual[:, :, :-1], m(x)[:, :, :-1])


if __name__ == "__main__":
    unittest.main()
