import unittest,numpy as np,torch
from features import extract,query,window
from model import CausalAux
class Tests(unittest.TestCase):
 def test_pcm_prefix(self):
  x=np.random.default_rng(1336).integers(-10000,10001,4000,dtype=np.int16);y=x.copy();y[2400:]=-y[2400:];a=extract(x);b=extract(y);p=extract(x[:2400]);self.assertTrue(np.array_equal(a[:15],b[:15]));self.assertTrue(np.array_equal(a[:15],p))
 def test_model_prefix(self):
  torch.manual_seed(5);m=CausalAux();m.eval();x=torch.randn(1,90,40);q=torch.zeros(1,9);y=x.clone();y[:,52:]=torch.randn_like(y[:,52:])
  with torch.no_grad():a=m(x,q);b=m(y,q);p=m(x[:,:52],q)
  self.assertTrue(torch.allclose(a[:,:52],b[:,:52],atol=1e-6,rtol=1e-6));self.assertTrue(torch.allclose(a[:,:52],p,atol=1e-6,rtol=1e-6))
 def test_query_no_label(self):
  q=query(['K','IH1','K'],['T']);self.assertEqual(q.sum(),2);self.assertEqual(q.shape,(9,))
 def test_window(self):
  x=np.ones((30,40),np.float32);v=window(x,12);self.assertEqual(v.shape,(64,40));self.assertEqual(v.sum(),480)
if __name__=='__main__':unittest.main()
