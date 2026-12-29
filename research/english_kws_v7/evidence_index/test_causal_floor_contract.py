import unittest
from causal_floor_contract import pcm_support,unused_tail,clipped_tail
class FloorTests(unittest.TestCase):
    def test_phase(self):
        self.assertEqual(pcm_support(76),12512)
        self.assertEqual(pcm_support(24),4192)
        self.assertEqual(unused_tail(12640),128)
        self.assertEqual(unused_tail(12512),0)
        self.assertEqual(unused_tail(4192),0)
    def test_reference(self):
        rows=[[0.],[-100.,-95.,-90.]]
        self.assertEqual(clipped_tail(rows,1),[[-100.,-95.,-90.]])
        self.assertEqual(clipped_tail(rows,1,reference='history'),[[-80.]*3])
    def test_future_not_used(self):
        rows=[[-2.],[-100.]]
        self.assertEqual(clipped_tail(rows,1,reference='history'),[[-82.]])
        self.assertEqual(clipped_tail(rows,1),[[-100.]])
    def test_invalid(self):
        for v in (0,-1):
            with self.assertRaises(ValueError):pcm_support(v)
        with self.assertRaises(ValueError):clipped_tail([[1]],2)
if __name__=='__main__':unittest.main()
