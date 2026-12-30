import unittest,numpy as np
from causal_blocks import windows,normalize,mel,RF,STRIDE
class Tests(unittest.TestCase):
 def test_clock(self):
  x=np.arange(12000);w,c,t=windows(x);self.assertEqual(w.shape[1],5200);self.assertEqual(c[0],200);self.assertEqual(t[0],1360);self.assertEqual(t[-1],(len(c)-1)*320+400);self.assertTrue(np.all(t<=len(x)));self.assertTrue(np.all(t-c>=200));self.assertTrue(np.all(t-c<=1160))
 def test_prefix_and_future(self):
  x=np.arange(12000);w,c,t=windows(x);n=t[11];y=x.copy();y[n:]=-999;v,_,_=windows(y);u,_,_=windows(x[:n]);np.testing.assert_array_equal(w[:3],v[:3]);np.testing.assert_array_equal(w[:3],u);np.testing.assert_array_equal(mel(normalize(w[:3])),mel(normalize(v[:3])))
 def test_empty(self):self.assertEqual(len(windows(np.zeros(100))[0]),0)
if __name__=='__main__':unittest.main()
