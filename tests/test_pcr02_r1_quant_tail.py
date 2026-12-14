import struct
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_quant_tail as q


class QuantTail(unittest.TestCase):
    def test_single_count(self):
        for index in (0, 200, 4479):
            for sign in (-1, 1):
                samples = struct.unpack("<4480h", q.pulse(index, sign))
                self.assertEqual(samples[index], sign)
                self.assertEqual(sum(map(abs, samples)), 1)
        for index, sign in ((-1, 1), (4480, -1), (0, 0), (12, 2)):
            with self.assertRaises(ValueError):
                q.pulse(index, sign)

    def test_wrong_source(self):
        with self.assertRaises(ValueError):
            list(q.controls([(0, bytes(32000))]*130))

    def test_aligned_context(self):
        clips = [(0, bytes(3000))]*124 + [(1, bytes(16000)), (2, bytes(32000))]
        start = 124*1500
        event = (1, start+12, start+8010, start+8050)
        origin = (start-128000)//1920*1920
        relative = (1, *(v-origin for v in event[1:]))
        with patch.object(q, "observe", side_effect=[([event], None), ([relative], None)]
                          + [([], None)]*4):
            self.assertEqual(q.context_probe(clips, None)["joined"], [(1, 12, 10, 50)])
        with patch.object(q, "observe", side_effect=[([event], None)] + [([], None)]*5):
            with self.assertRaises(ValueError):
                q.context_probe(clips, None)

    def test_unmatched_model(self):
        with patch.object(q.subprocess, "run") as run, \
             patch.object(q.blocks, "identity", return_value=("other", q.blocks.PACK)), \
             patch.object(q, "parse_delivery") as parse:
            with self.assertRaises(ValueError):
                q.observe(Path("replay"), bytes(1280))
            run.assert_called_once()
            parse.assert_not_called()
