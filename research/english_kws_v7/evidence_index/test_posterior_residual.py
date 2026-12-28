import unittest
import numpy as np
from posterior_residual import normalized_posterior,shifted_control,fit_train_scaler
class T(unittest.TestCase):
 def test_probs(self):
  p=np.array([[.1,.9],[.4,.6],[.7,.3],[.2,.8]])
  q=normalized_posterior(np.log(p));np.testing.assert_allclose(q,p,rtol=1e-6)
  np.testing.assert_allclose(shifted_control(q),np.roll(p,2,axis=0),rtol=1e-6)
  np.testing.assert_allclose(shifted_control(q).mean(0),q.mean(0))
 def test_invalid(self):
  for x in ([[0,0]],[[np.nan,0]],[[13,0]]):
   with self.assertRaises(ValueError):normalized_posterior(x)
  with self.assertRaises(ValueError):shifted_control([[.2,.2]])
 def test_scaler(self):
  mu,sd=fit_train_scaler([np.array([[1.,2.],[1.,4.]]),np.array([[1.,6.]])])
  np.testing.assert_allclose(mu,[1,4]);self.assertAlmostEqual(float(sd[0]),.02)
  with self.assertRaises(ValueError):fit_train_scaler([])
if __name__=='__main__':unittest.main()
