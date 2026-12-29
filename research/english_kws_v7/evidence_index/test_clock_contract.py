import unittest,numpy as np
from clock_contract import repeat_latest
class T(unittest.TestCase):
 def test_exact(self):
  c,x=repeat_latest(np.array([[1.],[2.]]),1280,320,2600,np.array([0.]));self.assertEqual(c.tolist(),[320,640,960,1280,1600,1920,2240,2560]);self.assertEqual(x[:,0].tolist(),[0,0,0,1,1,1,1,2])
 def test_prefix(self):
  a=np.arange(4)[:,None];t,x=repeat_latest(a,1280,640,5120,np.array([-1]))
  for n in t:
   _,q=repeat_latest(a[:n//1280],1280,640,int(n),np.array([-1]));np.testing.assert_array_equal(q,x[:len(q)])
 def test_invalid(self):
  with self.assertRaises(ValueError):repeat_latest(np.zeros((1,2)),1280,400,1280,np.zeros(2))
if __name__=='__main__':unittest.main()
