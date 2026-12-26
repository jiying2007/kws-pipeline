import unittest
import numpy as np
from hard_window_mining import top_windows,teacher_same_window,relative_negative_weights,teacher_contained_peak
from numpy_native_trainability import logsoftmax
class TestHardWindowMining(unittest.TestCase):
 def test_nms_and_invalid_age(self):
  a=np.full((6,4),-np.inf);a[0,3]=99;a[2,1]=4;a[3,2]=3.9;a[5,1]=3
  x=top_windows(a,2,.5);self.assertEqual(x,[(1,3,4.),(4,6,3.)])
 def test_teacher_exact_same_support(self):
  p=logsoftmax(np.zeros((10,3)));v=teacher_same_window(p,[1,2],1,3)
  self.assertEqual(v[1:],(2,7));self.assertIsNone(teacher_same_window(p,[1]*20,0,1))
 def test_weights(self):
  w=relative_negative_weights(0,[-1,None,-2]);self.assertAlmostEqual(w.sum(),1);self.assertGreater(w[2],w[0]);self.assertGreater(w[1],0)
 def test_teacher_peak_cannot_escape(self):
  z=np.full((10,5),-np.inf);z[0,0]=99;z[6,2]=8;z[7,1]=100;z[3,3]=9
  self.assertEqual(teacher_contained_peak(z,1,3),(8.,4,7))
if __name__=='__main__':unittest.main()
