import unittest,itertools,sys,numpy as np,torch
from occurrence import occurrence,label_windows,loss
sys.path.insert(0,'../v1374_ctc')
from ctc_mass import mass,released
class Test(unittest.TestCase):
 def test_exact(self):
  rng=np.random.default_rng(1376)
  for qs in [[(0,),(0,0),(1,2,1)],[(0,1),(1,1,1),(3,),(0,2,0,2)]]:
   p=rng.dirichlet(np.ones(5),size=(len(qs),8));z,first,rem=occurrence(torch.tensor(p),qs,4)
   for i,q in enumerate(qs):np.testing.assert_allclose(z[i].numpy(),mass(p[i:i+1],q,4)[0,1],atol=1e-12)
   np.testing.assert_allclose((z+rem).numpy(),1,atol=1e-12)
   np.testing.assert_allclose(first.sum(1).numpy(),z.numpy(),atol=1e-12)
 def test_nested(self):
  p=torch.tensor([[[.4,.6]]*5],dtype=torch.float64);a=occurrence(p[:,1:4],[(0,0)],1)[0];b=occurrence(p,[(0,0)],1)[0];self.assertGreaterEqual(float(b),float(a))
  for k in range(3,9):
   w=released(220,k);found=False
   for lo,L in w:
    if lo<30 or lo+L>190:continue
    pos,neg,near=label_windows(w,lo,lo+L,0);self.assertFalse(np.any(pos&neg));found|=bool(np.any(pos&~near))
   self.assertTrue(found)
  p,n,r=label_windows(np.array([[100,20],[90,40],[20,50]]),100,120,0);self.assertEqual(p.tolist(),[True,True,False]);self.assertEqual(n.tolist(),[False,False,True]);self.assertEqual(r.tolist(),[True,False,False])
 def test_gradient(self):
  torch.manual_seed(1376);x=torch.randn(3,6,5,dtype=torch.double,requires_grad=True)
  f=lambda z:occurrence(z.softmax(-1),[(0,1),(0,0),(2,)],4)[0]
  self.assertTrue(torch.autograd.gradcheck(f,(x,),eps=1e-6,atol=1e-6))
 def test_first_completion(self):
  p=torch.tensor([[[.4,.6]]*3],dtype=torch.float64);z,a,r=occurrence(p,[(0,)],1);np.testing.assert_allclose(a.numpy(),[[.4,.24,.144]],atol=1e-12)
if __name__=='__main__':unittest.main()
