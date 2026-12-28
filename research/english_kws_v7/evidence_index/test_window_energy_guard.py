import unittest,numpy as np
from window_energy_guard import energy_receipt
class EnergyGuardTests(unittest.TestCase):
 def test_distinguish(self):
  a=np.array([[0.,0.],[1/32768,-1/32768],[1/32,-1/32]],np.float32);r,g,e=energy_receipt(a,.001,1000);np.testing.assert_array_equal(e,[False,False,True]);self.assertTrue(np.isinf(g[0]));self.assertAlmostEqual(float(g[1]),32768)
 def test_parameters(self):
  for q in [(0,1),(.01,.1)]:
   with self.assertRaises(ValueError):energy_receipt([[0,1]],*q)
if __name__=='__main__':unittest.main()
