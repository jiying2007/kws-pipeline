import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_active_tail as tail


class ActiveTail(unittest.TestCase):
    def test_sweep_keeps_equal_length_and_includes_endpoints(self):
        def fake(binary, data, dual):
            self.assertEqual(len(data), 15362)
            self.assertTrue(dual)
            if data.find(b"x") in (2, 2+80*32):
                return [], [], [], ("m", "p")
            return [2], [640], [80], ("m", "p")

        with patch.object(tail, "evaluate", side_effect=fake):
            report = tail.focus(None, [(2, b"aa")]*129, [b"x"*15360])
        self.assertEqual(report["missed"], [[0, 0], [0, 80]])
        self.assertEqual(report["offsets"], {639: 15})

    def test_first_block_relative_power_and_length(self):
        def block(value):
            return value.to_bytes(2, "little", signed=True)*160

        body = block(-10)+block(100)+bytes(320*46)
        self.assertEqual(tail.active_tail(block(9)+body+block(1)), body)
        self.assertIsNone(tail.active_tail(body[:-2]))
        self.assertIsNone(tail.active_tail(bytes(320*60)))

    def test_clocks_and_categories(self):
        tail.check_clock([1, 2], [640, 711], [1, 2], [560, 711], 711)
        for words, ends in (([2], [640]), ([1], [1280])):
            with self.assertRaises(ValueError):
                tail.check_clock([1], [640], words, ends, 1280)
        with self.assertRaises(ValueError):
            tail.category(1, [1], [])
        self.assertEqual(tail.category(0, [], []), "negative")

    def test_late_loss_and_wrong_callback_are_retained(self):
        clips = [(0, b"a"), (1, b"b"), (2, b"c"), (1, b"d")]
        def fake(binary, data, dual):
            prefix = data[:1]
            speech = data[1:2] == b"x"
            words = []
            if prefix == b"b" or (prefix == b"a" and speech):
                words = [1]
            if prefix == b"c" and len(data) > 1 and not speech:
                words = [2]
            if prefix == b"d" and speech:
                words = [2]
            return words, [640] if words else [], [80] if words and dual else [], ("m", "p")

        with patch.object(tail, "evaluate", side_effect=fake):
            report = tail.experiment(None, clips, [b"x"*15360])
        rows = report["rows"]
        self.assertEqual(rows["late-0"]["empty"], 1)
        self.assertEqual(rows["late-40"]["hit"], 1)
        self.assertEqual(rows["miss-0"]["unexpected"], 1)
        self.assertEqual(rows["negative-0"]["unexpected"], 1)
        self.assertEqual(rows["early-0"]["hit"], 1)
        self.assertEqual(len(report["changed"]), 3)
