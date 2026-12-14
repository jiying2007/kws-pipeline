"""Causality and accounting of K2-only auxiliary proposals."""
import unittest
from tools.codex_assets.pcr02_k2_fusion import Event, merge, compare, block, bounded


class FusionTests(unittest.TestCase):
    def test_peak_span_limits(self):
        candidates = [Event(400, 400 + d, 2, 20480, "r4")
                      for d in (4480, 4800, 19200, 19520)]
        self.assertEqual(bounded(candidates), candidates[1:3])

    def test_delay_does_not_peek_past_deadline(self):
        aux = Event(100, 500, 2, 640, "r4")
        on_time = Event(300, 4400, 2, 4480, "r1")
        later = Event(300, 4500, 2, 5120, "r1")
        self.assertEqual(merge([on_time], [aux], 6400, 3840), [on_time])
        self.assertEqual(merge([later], [aux], 6400, 3840),
                         [Event(100, 500, 2, 4480, "r4")])

    def test_ready_time(self):
        self.assertEqual(block(720, 4000), 1280)
        self.assertEqual(block(720, 760), 760)
        self.assertEqual(block(1280, 3000), 1280)

    def test_tie_and_eof(self):
        primary = Event(100, 900, 1, 1280, "r1")
        aux = Event(200, 800, 2, 1280, "r4")
        self.assertEqual(merge([primary], [aux], 1280, 0), [primary])
        self.assertFalse(merge([], [aux], 1280, 3840))
        self.assertFalse(merge([], [Event(1, 2, 1, 640, "r4")], 1280, 0))

    def test_only_overlapping_k2_is_suppressed(self):
        aux = Event(100, 800, 2, 1280, "r4")
        early = Event(200, 1400, 2, 1920, "r1")
        other = Event(300, 2200, 1, 2560, "r1")
        late = Event(2500, 3100, 2, 3200, "r1")
        self.assertEqual(merge([early, other, late], [aux], 6400, 0), [aux, other, late])
        self.assertEqual(merge([early, other, late], [aux], 6400, 3840), [early, other, late])

    def test_unmatched_prefix_can_cost_a_valid_event(self):
        aux = Event(100, 1000, 2, 1280, "r4")
        primary = Event(950, 1500, 2, 1920, "r1")
        result = compare([(0, bytes(1600)), (2, bytes(12000))], [primary], [aux])
        self.assertEqual(result["instant"]["aux_extra"], 1)
        self.assertEqual(result["instant"]["lost"], 1)
        self.assertEqual(result["wait240"]["lost"], 0)

    def test_correct_plus_unmatched_is_not_strict(self):
        aux = Event(50, 500, 2, 640, "r4")
        primary = Event(100, 950, 1, 1280, "r1")
        result = compare([(1, bytes(4000))], [primary], [aux])
        self.assertEqual(result["instant"]["strict"], 0)
        self.assertEqual(result["base"]["strict"], 1)
