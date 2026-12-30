import itertools,unittest,sys,os
from pathlib import Path
import numpy as np,torch
from differentiable_recent import recent_probability
P=Path(__file__).resolve().parent;from path_features import PathFeatures
class Test(unittest.TestCase):
 def test_c11(self):
  v=os.environ.get('KWS_VITERBI_LIB');c=os.environ.get('KWS_RECENT_LIB');
  if not v or not c:self.skipTest('set KWS_VITERBI_LIB and KWS_RECENT_LIB for native parity')
  pf=PathFeatures(v,c);rng=np.random.default_rng(84)
  for T in (3,5,12,80):
   a=rng.random((4,T,6));a/=a.sum(-1,keepdims=True);lp=np.log(a);q=[[1],[1,1],[1,2,3],[2,1,2]]
   z=recent_probability(torch.tensor(lp,dtype=torch.float64),q,recent=2).numpy()
   for i,x in enumerate(q):
    r=pf.recent(pf.prepare(lp[i]),x,2);p=np.exp(r*len(x))if r>-999 else 0.
    self.assertAlmostEqual(z[i],p,places=6)
 def test_variable_lengths(self):
  x=torch.randn(3,7,6,dtype=torch.float64);p=x.log_softmax(-1);q=[[1,2],[2,2],[1]]
  y=recent_probability(p,q,[7,5,3],2)
  for j,n in enumerate([7,5,3]):torch.testing.assert_close(y[j],recent_probability(p[j:j+1,:n],q[j:j+1],recent=2)[0])
 def test_gradient(self):
  x=torch.randn(2,6,5,dtype=torch.float64,requires_grad=True);q=[[1,2],[2,2]];y=recent_probability(x.log_softmax(-1),q,recent=3)
  self.assertTrue(torch.autograd.gradcheck(lambda t:recent_probability(t.log_softmax(-1),q,recent=3),x,eps=1e-5,atol=1e-4))
 def test_exhaustive(self):
  rng=np.random.default_rng(10)
  for T in (2,3,4):
   a=rng.random((T,3));a/=a.sum(-1,keepdims=True)
   for q in ([1],[1,1],[1,2]):
    for R in range(1,T+1):
     total=0.
     for path in itertools.product(range(3),repeat=T):
      seq=[];success=False
      for i,t in enumerate(path):
       if t and(i==0 or path[i-1]!=t):
        seq.append(t)
        if i>=T-R and seq[-len(q):]==q:success=True
      if success:total+=np.prod([a[i,t]for i,t in enumerate(path)])
     pred=recent_probability(torch.tensor(np.log(a)[None]),[q],recent=R)[0].item();self.assertAlmostEqual(pred,total,places=10)
if __name__=='__main__':unittest.main()
