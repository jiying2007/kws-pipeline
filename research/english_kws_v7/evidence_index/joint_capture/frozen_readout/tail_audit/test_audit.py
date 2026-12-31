import unittest,numpy as np
from audit import collapse,contains,distance,segment,ctc_logp
class Audit(unittest.TestCase):
 def test_collapse_and_tail(self):
  s=collapse([0,1,1,0,1,2,0,3]);self.assertEqual(s,[1,1,2,3]);self.assertTrue(contains(s,[2,3]));self.assertFalse(contains(s,[2,2]))
 def test_length_matched_carrier(self):
  x=np.zeros((100,4),dtype=np.float32);a,b=segment(x,32000,14000,16400)
  self.assertEqual(len(a),len(b));self.assertEqual(a[0]-b[-1],2)
  self.assertTrue(np.all(b<a[0]))
 def test_edit_and_ctc(self):
  self.assertEqual(distance([1,3,2],[1,2]),1)
  l=np.log(np.array([[.05,.9,.05],[.9,.05,.05],[.05,.05,.9]],np.float32))
  self.assertGreater(ctc_logp(l,[1,2]),ctc_logp(l,[2,1]))
if __name__=='__main__':unittest.main()
