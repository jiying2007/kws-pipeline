import unittest
from tools.codex_assets import pcr02_r1_room_head as head


class RoomHead(unittest.TestCase):
    positive = (1.,)+(0.,)*139
    negative = (-1.,)+(0.,)*139

    def test_no_voice_or_room_leakage(self):
        rows = [
            (False, "A", 1, 1, 4., self.positive, True),
            (False, "A", 2, 0, 1., self.negative, False),
            (True, "B", 3, 1, 4., self.positive, True),
            (True, "B", 4, 0, 2., self.negative, False),
            (True, "B", 4, 0, 5., self.negative, True),
        ]
        result = head.evaluate(rows, {"A"}, {"B"})
        self.assertEqual(result["train_hits"], 2)
        self.assertEqual(result["logistic"]["positive_blocked"], 0)
        self.assertEqual(result["logistic"]["negative_blocked"], 2)
        self.assertEqual(result["logistic"]["negative_extra"], 1)
        self.assertEqual(result["wu_margin"]["negative_extra"], 0)
        rows.extend([(False, "B", 5, 1, -2., self.negative, True),
                     (True, "A", 6, 1, -2., self.negative, True)])
        self.assertEqual(result, head.evaluate(rows, {"A"}, {"B"}))
        with self.assertRaises(ValueError):
            head.evaluate(rows, {"A"}, {"A", "B"})
        with self.assertRaises(ValueError):
            head.evaluate(rows, {"A"}, {"A", "B"}, same_voices=True)
        control = head.evaluate(rows, {"A"}, {"A"}, same_voices=True)
        self.assertEqual(control["train_hits"], 2)
        self.assertEqual(control["logistic"]["positive"], 1)
        self.assertEqual(control["logistic"]["positive_blocked"], 1)

    def test_duplicate_offsets_do_not_reweight_a_source(self):
        rows = [(1, 0, 0., self.negative), (2, 1, 0., self.positive),
                (3, 1, 1., (0., 1.)+(0.,)*138)]
        a = head.fit(rows)
        b = head.fit(rows + [rows[1]]*3)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=12)

    def test_incomplete_classes_and_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            head.fit([(1, 1, 0., self.positive)])
        with self.assertRaises(ValueError):
            head.fit([(1, 1, 0., self.positive), (1, 0, 0., self.negative)])
        with self.assertRaises(ValueError):
            head.dot(self.positive, [1.])
