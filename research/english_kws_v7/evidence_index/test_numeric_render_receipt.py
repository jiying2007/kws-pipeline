import unittest,hashlib
from numeric_render_receipt import same_render_scales
class NumericRenderReceiptTests(unittest.TestCase):
 def sha(self,v,voice=9,seed=3):
  return hashlib.sha256(str([voice,v,seed]).encode()).hexdigest()
 def test_cast_only(self):
  a=[.333,1,.333];b=[.333,1.,.333]
  self.assertNotEqual(self.sha(a),self.sha(b))
  self.assertTrue(same_render_scales(9,3,a,b,self.sha(a),self.sha(b)))
 def test_mismatch(self):
  a=[.333,1,.333];b=[.333,1.1,.333]
  self.assertFalse(same_render_scales(9,3,a,b,self.sha(a),self.sha(b)))
  self.assertFalse(same_render_scales(9,3,a,a,self.sha(a),self.sha(a,voice=8)))
 def test_invalid(self):
  for a in ([.333,True,.333],[.333,float('nan'),.333],[.333,1e40,.333]):
   self.assertFalse(same_render_scales(9,3,a,a,self.sha(a),self.sha(a)))
