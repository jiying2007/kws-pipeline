import sys,unittest,itertools
from pathlib import Path
import numpy as np,torch
from pool import score,partition
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1343_vowel_anchor'));from interval import normalized
class Test(unittest.TestCase):
 def test_numpy_exact(self):
  rng=np.random.default_rng(1344)
  for m,n in itertools.product(range(1,5),range(4,10)):
   z=rng.normal(size=(2,n,5));q=rng.integers(0,5,size=(2,m));a=np.ones((2,m,n),bool);a[1,:,0]=False;l=np.array([m,max(1,m-1)]);x=torch.tensor(z,requires_grad=True);s=score(x,torch.tensor(q),torch.tensor(a),torch.tensor(l))
   exp=[]
   for i,k in enumerate(l):
    odds=np.stack([z[i,:,v]-np.logaddexp.reduce(np.delete(z[i],v,axis=1),axis=1)for v in q[i,:k]])
    exp.append(normalized(odds,a[i,:k])[0]/k)
   np.testing.assert_allclose(s.detach(),exp,atol=1e-10);s.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())
 def test_null(self):
  for n in (6,12):
   x=torch.zeros(1,n,3);q=torch.tensor([[1,2,1,2]]);a=torch.ones(1,4,n,dtype=torch.bool);z=score(x,q,a,torch.tensor([4]));self.assertAlmostEqual(float(z),-np.log(2),places=5)
 def test_invalid(self):
  with self.assertRaises(ValueError):score(torch.zeros(1,3,3),torch.tensor([[1,2]]),torch.zeros(1,2,3,dtype=torch.bool),torch.tensor([2]))
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
