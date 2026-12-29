import unittest,itertools,numpy as np
try:import torch
except ImportError:torch=None
if torch is not None:from ctc_identity_residual import conditional_residual,reference_posterior
@unittest.skipIf(torch is None,'torch required')
class IdentityResidual(unittest.TestCase):
 def test_blank_and_gradient(self):
  torch.manual_seed(4);b=torch.randn(4,2,5,dtype=torch.double);d=torch.randn(4,2,4,dtype=torch.double,requires_grad=True);x=conditional_residual(b,d);lp=b.log_softmax(-1)
  self.assertTrue(torch.equal(x[...,0],lp[...,0]));self.assertTrue(torch.allclose(torch.logsumexp(x,-1),torch.zeros_like(x[...,0]),atol=1e-12))
  self.assertTrue(torch.allclose(conditional_residual(b,torch.zeros_like(d)),lp,atol=1e-12))
  x[...,1:].sum().backward();self.assertTrue(torch.isfinite(d.grad).all())
 def test_brute_reference(self):
  x=np.log(np.array([[.4,.35,.25],[.25,.45,.30],[.5,.2,.3],[.2,.45,.35]]));T,C=x.shape
  for ref in [[],[1],[1,1],[1,2],[2,1,2]]:
   z=0.;post=np.zeros_like(x)
   for a in itertools.product(range(C),repeat=T):
    y=[c for i,c in enumerate(a) if c and (i==0 or c!=a[i-1])]
    if y!=ref:continue
    prob=np.exp(sum(x[i,c] for i,c in enumerate(a)));z+=prob
    for i,c in enumerate(a):post[i,c]+=prob
   logmass,b=reference_posterior(x,ref);self.assertAlmostEqual(np.exp(logmass),z,places=12);np.testing.assert_allclose(b,post/z,atol=1e-12)
   expected=-float(torch.nn.functional.ctc_loss(torch.tensor(x[:,None,:]),torch.tensor(ref,dtype=torch.long),torch.tensor([T]),torch.tensor([len(ref)]),reduction='sum'))
   self.assertAlmostEqual(logmass,expected,places=11)
 def test_invalid(self):
  with self.assertRaises(ValueError):reference_posterior(np.log(np.ones((2,2))*.5),[1,1])
  with self.assertRaises(ValueError):conditional_residual(torch.rand(2,3),torch.rand(2,3))
if __name__=='__main__':unittest.main()
