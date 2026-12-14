"""Small synthetic controls for speech context placement and scoring."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_flanks as flanks


class Flanks(unittest.TestCase):
    def test_select_prefix_by_energy(self):
        quiet = bytes(8960)
        loud = b"\x00\x80" * 4480
        groups = {1: ["short", "zero", "loud"]}
        audio = {"short": loud[:-2], "zero": quiet+loud, "loud": loud+quiet}
        self.assertEqual(flanks.continuations(groups, audio), [loud])
        with self.assertRaises(ValueError):
            flanks.continuations({1: ["zero"]}, audio)
        with self.assertRaises(ValueError):
            flanks.continuations({1: ["loud"], 2: ["loud"]}, audio)

    def test_context_lengths_and_grid(self):
        start = 99845
        stop = start + 8000
        audio = b"aa" * start + b"bb" * 8000 + b"cc" * 16000
        rows = list(flanks.variants(audio, (2, start, stop)))
        self.assertEqual(len(rows), 15)
        for name, shift, buf, (word, a, b) in rows:
            self.assertEqual(word, 2)
            self.assertEqual((a-start-shift) % 1920, 0)
            self.assertEqual(a-shift, 96005)
            self.assertEqual(b-a, 8000)
            self.assertEqual(buf[:shift*2], bytes(shift*2))
            self.assertEqual(buf[shift*2:a*2], (b"aa" if name in ("both", "before", "removed")
                                                else bytes(2)) * (a-shift))
            self.assertEqual(buf[a*2:b*2], (bytes(2) if name == "removed" else b"bb") * 8000)
            self.assertEqual(buf[b*2:], (b"cc" if name in ("both", "after", "removed")
                                         else bytes(2)) * 16000)

    def test_short_window(self):
        for target in [(1, 95999, 98000), (2, 96000, 100001), (1, 97000, 97000)]:
            with self.assertRaises(ValueError):
                list(flanks.variants(bytes(232000), target))

    def test_outside_target_rejected(self):
        result = SimpleNamespace(stdout=b'{"keyword_id":2,"slot":0,"end_sample":1200}\n',
                                 stderr=b"bytes=3200 events=1 test\nR1_BOUNDS 2 0 1\n")
        with patch.object(flanks.subprocess, "run", return_value=result):
            self.assertTrue(flanks.check("test", bytes(3200), (2, 719, 800)))
            with self.assertRaises(ValueError):
                flanks.check("test", bytes(3200), (2, 720, 800))
