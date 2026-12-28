import unittest
import numpy as np
from window_verifier import verify_features,verifier_logits
class TestWindowVerifier(unittest.TestCase):
 def test_state_coverage(self):
  x=np.eye(4)*3;z=verify_features(x,2,-1,2)
  np.testing.assert_allclose(z,[2,-1,2,3,3,3,3,0])
 def test_models(self):
  x=np.array([[1.,2.]])
  np.testing.assert_allclose(verifier_logits(x,{'out_w':np.ones(2),'out_b':0}),[3])
  np.testing.assert_allclose(verifier_logits(x,{'hidden_w':np.eye(2),'hidden_b':np.zeros(2),'out_w':np.ones(2),'out_b':0}),[np.tanh(1)+np.tanh(2)])
 def test_invalid(self):
  with self.assertRaises(ValueError):verify_features(np.ones((2,3)),1,0,2)
if __name__=='__main__':unittest.main()
