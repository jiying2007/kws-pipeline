import unittest,torch
from model import LocalContrast
class T(unittest.TestCase):
 def test_shape_grad(self):
  torch.manual_seed(1);m=LocalContrast();x=torch.randn(5,7,40);z=m(x);self.assertEqual(z.shape,(5,3));self.assertEqual(sum(p.numel()for p in m.parameters()),7075);z.square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()for p in m.parameters()))
 def test_batch_parity(self):
  m=LocalContrast().eval();x=torch.randn(3,7,40)
  with torch.no_grad():self.assertTrue(torch.allclose(m(x),torch.cat([m(a[None])for a in x]),atol=1e-6,rtol=1e-6))
if __name__=='__main__':unittest.main()
