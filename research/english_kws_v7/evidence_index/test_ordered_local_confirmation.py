import unittest
from ordered_local_confirmation import OrderedConfirmation,fuse_ordered
class OrderedLocalConfirmationTest(unittest.TestCase):
 def test_order_role_and_expiry(self):
  self.assertEqual(fuse_ordered([(100,0),(300,1),(400,0)],[(80,0),(150,1),(200,0),(500,1),(550,0)],120),[(200,0,100)])
 def test_edge_and_same_tick(self):
  self.assertEqual(fuse_ordered([(10,0),(12,0),(13,0)],[(13,0),(14,0)],3),[(13,0,13)])
 def test_causality(self):
  m=OrderedConfirmation(10);self.assertEqual(m.step(3,[1]),[]);self.assertEqual(m.step(4,[],[1]),[(4,1,3)])
  with self.assertRaises(ValueError):m.step(2)
