import unittest,torch,numpy as np
from train import alignment,create_head,ResidualHead
from vocab_migration import expand
class Tests(unittest.TestCase):
 def test_alignment(self):
  self.assertEqual(alignment([1,26,1],[1,26,1],26),(0,1))
  self.assertEqual(alignment([1,1],[1,26,1],26),(1,0))
 def test_expand(self):
  c=dict(mu=np.zeros(3),vocab=['<blank>','B'],state={'weight':torch.ones(2,3),'bias':torch.zeros(2)})
  o=create_head(c,c['vocab']);n=create_head(c,expand(c['vocab']));x=torch.ones(2,3)
  self.assertTrue(torch.equal(o(x),n(x)[:,:2]))
  self.assertEqual(n.out_features,40)
  residual=ResidualHead(n);self.assertTrue(torch.equal(residual(x),n(x)))
  residual(x).sum().backward();self.assertTrue(torch.isfinite(residual.up.weight.grad).all())
if __name__=='__main__':unittest.main()
