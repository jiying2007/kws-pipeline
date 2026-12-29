import unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,"optional PyTorch unavailable")
class CausalMultiscaleTests(unittest.TestCase):
 def test_prefix_exact(self):
  from causal_multiscale_emission import CausalMultiscaleEmission
  torch.manual_seed(1);torch.set_num_threads(1);m=CausalMultiscaleEmission().eval();x=torch.randn(2,41,160)
  with torch.no_grad():
   a=m(x);b=m(x[:,:17]);c=m(torch.cat([x[:,:17],torch.randn(2,24,160)],1))
  torch.testing.assert_close(a[:,:17],b,atol=2e-6,rtol=2e-6)
  torch.testing.assert_close(c[:,:17],b,atol=2e-6,rtol=2e-6)
  self.assertLess(sum(p.numel()for p in m.parameters()),100000)
 def test_chunk_state(self):
  from causal_multiscale_emission import CausalMultiscaleEmission,initial_stream_state,stream_step
  torch.manual_seed(3);torch.set_num_threads(1);m=CausalMultiscaleEmission().eval();x=torch.randn(2,37,160);state=initial_stream_state(m,2);parts=[]
  with torch.no_grad():
   for a,b in [(0,1),(1,7),(7,19),(19,20),(20,37)]:
    z,state=stream_step(m,x[:,a:b],state);parts.append(z)
   torch.testing.assert_close(torch.cat(parts,1),m(x),atol=2e-6,rtol=2e-6)
  self.assertEqual(sum(c.numel()for c in state[0])+state[1].numel(),2048)
if __name__=='__main__':unittest.main()
