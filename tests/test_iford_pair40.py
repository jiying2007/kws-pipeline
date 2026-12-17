from types import SimpleNamespace
import unittest

from tools.codex_assets.iford_joint37 import prioritized
from tools.codex_assets.iford_pair40 import deliveries, paired


class Pair40(unittest.TestCase):
    def test_block_boundary(self):
        result = SimpleNamespace(stdout=b'{"keyword_id":2,"slot":0,"end_sample":600}',
                                 stderr=b'bytes=1280 events=1 ok\nR1_DELIVERY 2 640')
        self.assertEqual(deliveries(result, bytes(1280)), [[0, 2]])
        result.stderr = b'bytes=1280 events=1 ok\nR1_DELIVERY 1 640'
        with self.assertRaises(ValueError):
            deliveries(result, bytes(1280))

    def test_strict_paired(self):
        spans = [(0, 3, 1, ""), (3, 5, 2, ""), (5, 6, 0, "")]
        a, b = paired(spans, [[0,1], [3,2]], [[0,1], [1,1], [3,2]])
        self.assertEqual((a["r1_only"], b["both"]), (1, 1))

    def test_only_cross_word_before_delivery(self):
        low = (2, 1, .37)
        high = (15, 2, .4)
        self.assertEqual(list(prioritized([low, (3, 1, .5), high], .4)), [high])
        self.assertEqual(list(prioritized([low, (16, 2, .5)], .4)), [low])
        self.assertEqual(list(prioritized([(2, 1, .4), high], .4)), [(2, 1, .4)])
        self.assertEqual(list(prioritized([low, high, (44, 1, .5), (45, 1, .5)], .4)),
                         [high, (45, 1, .5)])
