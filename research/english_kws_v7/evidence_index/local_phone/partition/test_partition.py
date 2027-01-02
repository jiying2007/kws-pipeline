import itertools,math,sys,unittest
from pathlib import Path
import numpy as np,torch
from partition import torch_free,adjusted,hard_window
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1357_rerank'))
from background import free_windows
class Test(unittest.TestCase):
 def test_enum_gradient(self):
  torch.manual_seed(19)
  z=torch.randn(3,7,4,dtype=torch.float64,requires_grad=True);p=z.log_softmax(-1);n=torch.tensor([4,6,7]);u=torch.tensor([1,2,3]);v=torch_free(p,n,u)
  for i,(t,k) in enumerate(zip(n.tolist(),u.tolist())):
   terms=[]
   for cut in itertools.combinations(range(1,t),k-1):
    b=(0,)+cut+(t,)
    for q in itertools.product(range(4),repeat=k):
     terms.append(sum(p[i,b[j]:b[j+1],q[j]].sum()for j in range(k)))
   want=(torch.logsumexp(torch.stack(terms),0)-math.log(math.comb(t-1,k-1)))/t
   self.assertLess(abs(float(v[i]-want)),1e-10)
  v.sum().backward();self.assertTrue(bool(torch.isfinite(z.grad).all()))
 def test_numpy(self):
  p=torch.randn(4,80,40,dtype=torch.float64).log_softmax(-1);n=torch.tensor([12,30,60,80]);u=torch.tensor([3,5,6,8]);v=torch_free(p,n,u).numpy()
  for i,(t,k)in enumerate(zip(n.tolist(),u.tolist())): self.assertAlmostEqual(v[i],free_windows(p[i].numpy(),np.array([t]),t,k)[0],places=10)
 def test_upper_bound(self):
  from sys import path
  path.insert(0,str(Path(__file__).resolve().parent.parent/'v1355_segmental'))
  from segment import torch_score
  p=torch.randn(4,80,40,dtype=torch.float64).log_softmax(-1);n=torch.tensor([12,30,60,80]);u=torch.tensor([3,5,6,8]);q=torch.randint(40,(4,8));raw=torch_score(p,q,n,u);f=torch_free(p,n,u)
  self.assertTrue(bool((raw<=f+1e-10).all()));self.assertTrue(bool((adjusted(raw,f,n,u)<=raw).all()))
 def test_exact_mining(self):
  rng=np.random.default_rng(88);z=rng.normal(size=(90,4));z-=np.logaddexp.reduce(z,axis=1)[:,None]
  ends=np.arange(8,91,4);u=3;g=np.full((len(ends),4),-1e6);valid=np.ones_like(g,dtype=bool)
  for k,e in enumerate(ends):
   for j,m in enumerate((4,6,8,10)):
    if e>=m*u:g[k,j]=free_windows(z,np.array([e]),m*u,u)[0]-rng.random()*2
  w,_=hard_window(z,ends,g,valid,u,free_windows,True,{})
  candidates=[]
  for k,e in enumerate(ends):
   j=g[k].argmax();r=g[k,j];n=(4,6,8,10)[j]*u
   if r>-1e5:candidates.append((r+min(0,r-free_windows(z,np.array([e]),n,u)[0])*n/u,-e,(e-n,n)))
  self.assertEqual(w,max(candidates)[-1])
if __name__=='__main__':unittest.main()
