import unittest
try:import torch
except ImportError:torch=None
if torch is not None:
 from early_hidden import capture_block
 from torch import nn
@unittest.skipIf(torch is None,'torch required')
class CaptureTest(unittest.TestCase):
 def test_exact_and_cleanup(self):
  class Model(nn.Module):
   def __init__(self):
    super().__init__();self.a=nn.Linear(4,3);self.b=nn.Linear(3,2);self.calls=0
   def forward(self,x):
    y=self.a(x);self.calls+=1;return self.b(y)
  m=Model().eval();x=torch.arange(4.).reshape(1,4);wanted=m.a(x).detach()
  actual=capture_block(m,m.a,{'x':x});self.assertTrue(torch.equal(actual,wanted));self.assertEqual(m.calls,0)
  m(x);self.assertEqual(m.calls,1)
  with self.assertRaises(ValueError):capture_block(m.train(),m.a,{'x':x})
 def test_missing_block(self):
  m=nn.Identity().eval();b=nn.Identity().eval()
  with self.assertRaises(RuntimeError):capture_block(m,b,{'input':torch.ones(2)})
if __name__=='__main__':unittest.main()
