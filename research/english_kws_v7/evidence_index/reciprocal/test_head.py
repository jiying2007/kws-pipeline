import unittest,itertools,math
import numpy as np,torch
from head import Head,partition,windows,WINDOW,MAXQ,PAD
class Test(unittest.TestCase):
 def test_partition(self):
  rng=np.random.default_rng(1346)
  for n,m in itertools.product(range(3,9),range(1,4)):
   x=rng.normal(size=(1,m,n));v=np.ones((1,n),bool)
   p=partition(torch.from_numpy(x),torch.from_numpy(v),torch.tensor([m]))[0]
   z=np.logaddexp.reduce([sum(x[0,i,k]for i,k in enumerate(path))for path in itertools.combinations(range(n),m)])
   self.assertAlmostEqual(float(p),float(z),places=9)
   k=partition(torch.zeros_like(torch.from_numpy(x)),torch.from_numpy(v),torch.tensor([m]))[0];self.assertAlmostEqual(float(k),math.log(math.comb(n,m)),places=9)
 def test_prefix(self):
  rng=np.random.default_rng(5);a=rng.normal(size=(100,64)).astype(np.float32);b=a.copy();b[50:]=rng.normal(size=b[50:].shape)
  h=Head().eval();q=np.full((1,MAXQ),PAD,np.int64);q[0,:3]=[1,2,3]
  aa,v=windows(a,[50]);bb,w=windows(b,[50]);np.testing.assert_array_equal(aa,bb)
  with torch.no_grad():
   x=h(torch.tensor(aa),torch.tensor(v),torch.tensor(q),torch.tensor([3]));y=h(torch.tensor(bb),torch.tensor(w),torch.tensor(q),torch.tensor([3]))
  self.assertTrue(torch.equal(x,y))
 def test_gradient(self):
  h=Head();x=torch.randn(3,WINDOW,64);q=torch.full((3,MAXQ),PAD);q[:,:4]=torch.tensor([[1,2,3,4],[3,2,1,0],[2,1,4,3]]);v=torch.ones(3,WINDOW,dtype=torch.bool);v[1,:10]=False;z=h(x,v,q,torch.tensor([4,4,4]));z.sum().backward();self.assertTrue(all(torch.isfinite(p.grad).all()for p in h.parameters()))
if __name__=='__main__':torch.set_num_threads(1);unittest.main()
