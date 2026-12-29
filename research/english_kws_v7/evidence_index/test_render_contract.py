import unittest,numpy as np
from render_contract import *
class T(unittest.TestCase):
 def test_deletion(self):self.assertEqual(single_deletion(['P','V','OY','S'],['P','OY','S'],'V'),1)
 def test_bad(self):
  for a,b in [(['V','V','X'],['V','X']),(['V','X'],['Y']),(['V'],[])]:
   with self.assertRaises(ValueError):single_deletion(a,b,'V')
 def test_noop(self):
  a=np.zeros(3,np.float32);verify_noop(a,a.copy())
  with self.assertRaises(ValueError):verify_noop(a,a.astype(np.float64))
  with self.assertRaises(ValueError):verify_noop(a,a+1)
if __name__=='__main__':unittest.main()
