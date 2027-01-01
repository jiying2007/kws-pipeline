import itertools,unittest,numpy as np,torch
from segment import numpy_score,torch_score,stream_scores
class Test(unittest.TestCase):
 def test_exhaustive(self):
  rng=np.random.default_rng(1355)
  for t in range(2,9):
   for u in range(1,t+1):
    p=rng.uniform(.01,.9,(t,4));q=[i%4 for i in range(u)];lp=np.log(p)
    vals=[]
    for cut in itertools.combinations(range(1,t),u-1):
     b=(0,)+cut+(t,);vals.append(np.prod([p[j,k]for i,k in enumerate(q)for j in range(b[i],b[i+1])]))
    z=np.log(np.mean(vals))/t;self.assertAlmostEqual(numpy_score(lp,q),z,places=12)
    a=torch.tensor(lp[None],requires_grad=True);x=torch_score(a,torch.tensor([q]),torch.tensor([t]),torch.tensor([u]));self.assertAlmostEqual(x.item(),z,places=10);x.sum().backward();self.assertTrue(torch.isfinite(a.grad).all())
 def test_constant(self):
  a=np.full((24,40),np.log(.025));self.assertAlmostEqual(numpy_score(a,[1,2,2,3]),np.log(.025),places=12)
 def test_stream(self):
  rng=np.random.default_rng(1355);x=np.log(rng.uniform(.015,.8,(95,5)));q=[1,2,2];ends=np.array([6,20,50]);z=stream_scores(x,q,ends)
  for i,e in enumerate(ends):
   vals=[numpy_score(x[e-d*len(q):e],q)for d in (4,6,8,10)if e>=d*len(q)]
   self.assertAlmostEqual(z[i],max(vals)if vals else -1e6,places=12)
  x[50:]=0;np.testing.assert_array_equal(z,stream_scores(x,q,ends))
 def test_variable(self):
  x=torch.log_softmax(torch.randn(2,15,40,dtype=torch.float64),dim=-1).requires_grad_();q=torch.tensor([[2,2,3,0],[1,4,7,2]])
  n=torch.tensor([9,15]);u=torch.tensor([3,4]);a=torch_score(x,q,n,u)
  for i in (0,1):self.assertAlmostEqual(a[i].item(),numpy_score(x[i,:n[i]].detach().numpy(),q[i,:u[i]].tolist()),places=11)
  a.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())
if __name__=='__main__':unittest.main()
