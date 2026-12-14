import unittest

from tools.codex_assets import pcr02_r1_delivery_clock as clock


class DeliveryClock(unittest.TestCase):
    def test_pending_and_short_tail(self):
        result = clock.measure([(1, 1, 3), (2, 16, 17)], [6480, 8880], [7040, 8931],
                               8931, [(1, 0, 2000), (2, 7400, 8900)])
        self.assertEqual(result["wait_samples"], {4320: 1, 0: 1})
        self.assertEqual(result["rounding_samples"], {560: 1, 51: 1})
        self.assertEqual(result["crossings"], [[0, 1, 160, 4320, 560], [1, 2, -20, 0, 51]])

    def test_invalid_dependency_or_block(self):
        for first, last, fine, block in [(2, 1, 1200, 1280), (0, 2, 1600, 1920),
                                         (0, 0, 721, 1280), (0, 0, 720, 1920)]:
            with self.assertRaises(ValueError):
                clock.measure([(1, first, last)], [fine], [block], 2000, [])
        with self.assertRaises(ValueError):
            clock.measure([], [720], [], 2000, [])

    def test_diagnostic_clock_cannot_be_imported_as_vendor_blocks(self):
        clock.field.validate_delivery([720], 1, 2000, step=True)
        with self.assertRaises(ValueError):
            clock.field.validate_delivery([720], 1, 2000)
