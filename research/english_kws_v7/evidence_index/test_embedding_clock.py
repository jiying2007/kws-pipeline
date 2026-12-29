import numpy as np,unittest
from embedding_clock import windows
class T(unittest.TestCase):
 def test_no_future(self):
  a=np.arange(12,dtype=np.int16);t,w=windows(a,5,3)
  self.assertEqual(t.tolist(),[3,6,9,12]);np.testing.assert_array_equal(w[0],[0,0,0,1,2]);np.testing.assert_array_equal(w[-1],[7,8,9,10,11])
 def test_prefix(self):
  a=np.arange(100,dtype=np.int16);t,w=windows(a,16,7)
  for i,c in enumerate(t):
   z,x=windows(a[:c],16,7);self.assertEqual(c,z[-1]);np.testing.assert_array_equal(x[-1],w[i])
 def test_invalid(self):
  for a in [np.zeros(5,np.float32),np.zeros((2,5),np.int16)]:
   with self.assertRaises(ValueError):windows(a)
 def test_short(self):self.assertEqual(windows(np.zeros(3,np.int16),8,4)[1].shape,(0,8))
if __name__=='__main__':unittest.main()
