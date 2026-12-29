import sys,json,hashlib,time,unittest
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;sys.path[:0]=['/tmp/v1269_input','v1134/public'];from input_adapter import Correction
from zipa_frontend import fbank_native
torch.set_num_threads(1)
def load(a):
 z=np.load(P/(a+'.npz'));m=Correction(torch.tensor(z['mean']),torch.tensor(z['std']));m.load_state_dict({k:torch.tensor(v)for k,v in z.items()});return m.eval()
class Tests(unittest.TestCase):
 def setUp(self):self.models={k:load(k)for k in ('reconstruction','direct')};self.x=torch.randn(1,95,80)
 def test_candidate_bounds(self):
  for m in self.models.values():self.assertLessEqual(float((m(self.x)-self.x).abs().max().detach()),8.00001)
 def test_finite(self):
  for m in self.models.values():self.assertTrue(torch.isfinite(m(self.x)).all())
 def test_causal(self):
  for m in self.models.values():self.assertLess(float((m(self.x)[:,:50]-m(self.x[:,:50])).abs().max().detach()),1e-5)
 def test_hash(self):
  r=json.load(open(P/'train-result.json'))
  for arm in self.models:self.assertEqual(hashlib.sha256((P/(arm+'.npz')).read_bytes()).hexdigest(),r[arm]['sha'])
if __name__=='__main__':unittest.main()
