import unittest,torch,numpy as np
from train import init_head
import importlib.util
from pathlib import Path
_s=importlib.util.spec_from_file_location('context_summary',Path(__file__).resolve().parent/'summarize.py');_m=importlib.util.module_from_spec(_s);_s.loader.exec_module(_m);summary=_m.summary
class Tests(unittest.TestCase):
 def test_fusion_zero(self):
  c=dict(vocab=['<blank>','HH','TH'],mu=np.zeros(3),state=dict(weight=torch.randn(3,3),bias=torch.randn(3)))
  a,b=init_head(c,False),init_head(c,True);x=torch.randn(5,3);y=torch.randn(5,3)
  self.assertTrue(torch.allclose(a(x),b(torch.cat([x,y],-1)),atol=1e-6))
  b(torch.cat([x,y],-1)).sum().backward();self.assertTrue(torch.isfinite(b.low.weight.grad).all());self.assertTrue((b.low.weight.grad!=0).any())
 def test_target_false(self):
  rows=[dict(pair=0,role=i,unique=True,foil=0,foreign=0,exact=True,edits=0,ref_len=3,target_ref={'HH':1-i,'TH':0},target_correct={'HH':1-i,'TH':0},target_emit={'HH':1,'TH':0})for i in (0,1)]
  z=summary(rows);self.assertEqual(z['target']['HH']['absent_trigger'],1);self.assertEqual(z['target']['HH']['correct'],1);self.assertEqual(z['complete'],1)
if __name__=='__main__':unittest.main()
