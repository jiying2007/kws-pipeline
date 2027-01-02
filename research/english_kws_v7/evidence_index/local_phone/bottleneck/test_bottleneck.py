import unittest,itertools,numpy as np,torch
from bottleneck import *
class Tests(unittest.TestCase):
 def test_exact(self):
  rng=np.random.default_rng(1362);z=rng.normal(size=(21,39));q=(1,2,3);y=numpy_path(z,q)
  for t in range(1,22):
   a=-1e4
   for ds in itertools.product(range(MIN_D,MAX_D+1),repeat=len(q)):
    if sum(ds)>t:continue
    st=t-sum(ds);s=[]
    for d,p in zip(ds,q):s.append(z[st:st+d,p].mean());st+=d
    a=max(a,min(s))
   self.assertAlmostEqual(a,y[t-1],places=11)
  zz=torch.tensor(z[None],requires_grad=True);v=torch_path(zz,torch.tensor([q]),torch.tensor([3]));np.testing.assert_allclose(v.detach().numpy()[0],y,atol=1e-12)
  v[0,-1].backward();self.assertTrue(torch.isfinite(zz.grad).all())
 def test_prefix_and_repeat(self):
  z=np.full((29,39),-5.);z[1:5,2]=4;z[5:9,3]=4;z[9:13,2]=4
  q=(2,3,2);v=numpy_path(z,q);self.assertEqual(v[12],4);self.assertLess(v[7],0)
  np.testing.assert_allclose(v[:16],numpy_path(z[:16],q),atol=1e-12)
 def test_variable(self):
  rng=np.random.default_rng(2);z=rng.normal(size=(2,40,39));q=np.array([[1,2,0,0],[1,2,3,4]]);u=[2,4]
  a=torch_path(torch.tensor(z),torch.tensor(q),torch.tensor(u)).detach().numpy()
  for i in range(2):np.testing.assert_allclose(a[i],numpy_path(z[i],q[i,:u[i]]),atol=1e-12)
if __name__=='__main__':unittest.main()
