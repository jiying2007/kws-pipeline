import unittest,numpy as np
from factorized_event import factorize,interval_mean,mean_backward,aux_loss
class FactorizedTests(unittest.TestCase):
 def test_exact_factorization(self):
  x=np.array([[[.2,-.4],[-np.inf,-np.inf]],[[.7,.6],[-.1,-np.inf]]]);c=np.zeros((2,2))
  u,p,s=factorize(x,c);np.testing.assert_array_equal(s,x)
  v=np.isfinite(x).any(2)
  np.testing.assert_allclose(np.exp(u[v,None])*p[v],np.exp(x[v]))
 def test_mean_gradient(self):
  h=np.arange(12,dtype=float).reshape(4,3);g=np.arange(36,dtype=float).reshape(4,3,3)
  d=mean_backward(g,4)
  for idx in np.ndindex(h.shape):
   a=h.copy();a[idx]+=1e-5;b=h.copy();b[idx]-=1e-5
   self.assertAlmostEqual(d[idx],float(np.sum((interval_mean(a,3)-interval_mean(b,3))*g)/2e-5),places=6)
 def test_aux_exact_gradient(self):
  x=np.array([[[.2,-.4],[-np.inf,-np.inf]],[[.7,.6],[-.1,.2]]]);c=np.array([[.07,0.],[.2,-.1]])
  pos=[(0,np.array([[False,False],[True,True]]))];neg=[np.array([[True,False],[False,False]])]
  l,g,d,S=aux_loss(x,c,pos,neg)
  for idx in zip(*np.where(np.isfinite(x))):
   a=x.copy();b=x.copy();a[idx]+=1e-5;b[idx]-=1e-5
   self.assertAlmostEqual(g[idx],(aux_loss(a,c,pos,neg)[0]-aux_loss(b,c,pos,neg)[0])/2e-5,places=6)
  for idx in np.ndindex(c.shape):
   a=c.copy();b=c.copy();a[idx]+=1e-5;b[idx]-=1e-5
   self.assertAlmostEqual(d[idx],(aux_loss(x,a,pos,neg)[0]-aux_loss(x,b,pos,neg)[0])/2e-5,places=6)
