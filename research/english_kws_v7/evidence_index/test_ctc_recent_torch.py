import unittest,importlib.util
import numpy as np
from ctc_recent_completion import recent_completion_batch
HAS_TORCH=importlib.util.find_spec('torch') is not None
if HAS_TORCH:
 import torch
 from ctc_recent_torch import recent_mass
@unittest.skipUnless(HAS_TORCH,'optional torch research dependency')
class RecentTorchTests(unittest.TestCase):
 def test_exact_mixed_queries(self):
  rng=np.random.default_rng(55);x=rng.normal(size=(4,7,6));qs=[(1,2),(2,2,3),(1,),(3,1,2,3)];ls=[7,5,6,7]
  z=torch.tensor(x,dtype=torch.float64,requires_grad=True);got=recent_mass(z,ls,qs,4)
  ref=[recent_completion_batch([x[i,:l]],q,4)[0]for i,(l,q)in enumerate(zip(ls,qs))]
  np.testing.assert_allclose(got.detach().numpy(),ref,atol=1e-12,rtol=0)
  got.sum().backward();self.assertTrue(torch.isfinite(z.grad).all());self.assertTrue(torch.all(z.grad[1,5:]==0))
 def test_grad_numeric(self):
  rng=np.random.default_rng(3);x=torch.tensor(rng.normal(size=(1,5,4)),dtype=torch.float64,requires_grad=True)
  self.assertTrue(torch.autograd.gradcheck(lambda a:recent_mass(a,[5],[(1,2)],3),(x,),eps=1e-6,atol=1e-5))
if __name__=='__main__':unittest.main()
