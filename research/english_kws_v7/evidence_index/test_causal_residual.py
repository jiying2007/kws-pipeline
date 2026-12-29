import unittest,torch
from causal_residual import Net,aligned_pcm_clock,local_support,history_support
class ResidualTest(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(1252);torch.set_num_threads(1)
  self.base=Net('base');self.x=torch.randn(2,17,160);self.z=torch.randn(2,17,288)
 def test_branch_off(self):
  for arm in ('mel','local','history'):
   m=Net(arm);m.load_state_dict(self.base.state_dict(),strict=False)
   self.assertTrue(torch.equal(m(self.x,self.z),self.base(self.x)))
   with torch.no_grad():m.res.weight.fill_(.01)
   self.assertTrue(torch.equal(m(self.x,self.z,False),self.base(self.x)))
 def test_prefix(self):
  m=Net('local');m.load_state_dict(self.base.state_dict(),strict=False)
  with torch.no_grad():m.res.weight.normal_(0,.03)
  self.assertLess((m(self.x,self.z)[:,:9]-m(self.x[:,:9],self.z[:,:9])).abs().max().item(),1e-5)
 def test_capacity(self):
  counts=[sum(p.numel()for p in Net(a).parameters())for a in ('mel','local','history')]
  self.assertEqual(counts,[counts[0]]*3);self.assertEqual(counts[0]-sum(p.numel()for p in self.base.parameters()),288*96)
 def test_geometry(self):
  self.assertEqual(aligned_pcm_clock(0),560);self.assertEqual(aligned_pcm_clock(3),1520)
  self.assertEqual((local_support()-512)%160,0);self.assertEqual((history_support()-512)%160,0)
  with self.assertRaises(ValueError):aligned_pcm_clock(-1)
if __name__=='__main__':unittest.main()
