import unittest
from tools.codex_assets import pcr02_r1_joins as joins
from tools.codex_assets.pcr02_r1_longpair import greetings


class JoinTest(unittest.TestCase):
    def test_same_target_and_phase(self):
        target = b"BB" * 4800
        prefix = b"AA" * 5000
        silent, start = joins.join(prefix, target, None)
        self.assertEqual(silent[:2*start], bytes(start*2))
        for gap in joins.GAPS:
            pcm, offset = joins.join(prefix, target, gap)
            self.assertEqual(offset, start)
            self.assertEqual(pcm[2*start:], silent[2*start:])
            self.assertTrue(pcm[:2*start].endswith(prefix + bytes(32*gap)))
        with self.assertRaises(ValueError):
            joins.join(prefix, target, -1)

    def test_trace(self):
        def outcome(*events):
            return joins.outcome(events, 100, 200, 2)
        self.assertEqual(outcome(), "miss")
        self.assertEqual(outcome((1, 100, 101)), "cross")
        self.assertEqual(outcome((1, 99, 100)), "other")
        self.assertEqual(outcome((2, 101, 5000)), "hit")
        self.assertEqual(outcome((2, 101, 5001)), "other")
        self.assertEqual(outcome((2, 100, 101)), "other")
        self.assertEqual(outcome((1, 99, 105), (2, 109, 200)), "multiple")

    def test_one_per_speaker_including_prior_case(self):
        order = [f"{i%20}_{i}.wav" for i in range(1240)]
        lines = [name + "\t你好" for name in order]
        chosen = greetings(order, lines)
        self.assertEqual(len(chosen), 20)
        self.assertIn(order[1235], chosen)
        self.assertNotIn(order[1235 % 20], chosen)
        with self.assertRaises(ValueError):
            greetings(order, [name + "\t你好米" for name in order])
