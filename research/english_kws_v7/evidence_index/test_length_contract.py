import math,unittest
from length_contract import *
class Test(unittest.TestCase):
 def test_per_phone(self):self.assertAlmostEqual(log_evidence(.01,2,True),math.log(.1))
 def test_zero(self):self.assertEqual(log_evidence(0,3,True),-math.inf)
 def test_negative_max(self):
  self.assertGreater(strict_cutoff([-10.,-5.]),-5.)
  self.assertIsNone(strict_cutoff([-math.inf]))
 def test_gate(self):
  self.assertEqual(contrastive(-3,[-4,-5]),-3);self.assertEqual(contrastive(-3,[-3]),-math.inf)
 def test_invalid(self):
  for a,b in [(1.01,2),(-1,2),(.2,0),(float('nan'),2)]:
   with self.assertRaises(ValueError):log_evidence(a,b)
  with self.assertRaises(ValueError):strict_cutoff([])
if __name__=='__main__':unittest.main()
