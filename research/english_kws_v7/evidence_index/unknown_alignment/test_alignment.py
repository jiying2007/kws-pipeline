import itertools,unittest
import numpy as np
from alignment import align,mask_body,teacher_add
class Test(unittest.TestCase):
 def test_enumerate(self):
  rng=np.random.default_rng(42)
  for seq in ([1],[1,2],[1,1]):
   for T in range(1,6):
    p=rng.uniform(.1,1,(T,4));p/=p.sum(1,keepdims=True);z,g,_=align(np.log(p),seq,[0,3],np.ones((T,len(seq)),bool))
    mass=0.;state=np.zeros((T,len(seq)))
    for path in itertools.product(range(4),repeat=T):
     a=[0 if c==3 else c for c in path];c=[v for i,v in enumerate(a)if v and (i==0 or a[i-1]!=v)]
     if c==list(seq):
      wt=np.prod([p[t,v]for t,v in enumerate(path)]);mass+=wt;j=-1
      for t,v in enumerate(a):
       if v and (t==0 or a[t-1]!=v):j+=1
       if v:state[t,j]+=wt
    self.assertAlmostEqual(float(np.exp(z)),mass,places=10)
    if mass:np.testing.assert_allclose(g,state/mass,atol=1e-10)
 def test_allowed(self):
  p=np.full((3,3),1/3);z,g,_=align(np.log(p),[1,2],[0],np.zeros((3,2),bool));self.assertIsNone(g)
 def test_unchanged(self):
  y=np.zeros((10,40),np.float32);y[:,39]=.6;y[:,1]=.4;b=[0,800];m=mask_body(y,b)
  v=teacher_add(m,y,b,[2],np.arange(0,801,320),np.ones((3,1)),np.ones((3,1))*.3)
  c=(np.arange(len(y))+1)*160-640;inside=(c>=0)&(c<800)
  np.testing.assert_array_equal(v[~inside],y[~inside]);np.testing.assert_array_equal(v[:,1],y[:,1]);self.assertTrue(np.all(v.sum(1)<=1.000001))
if __name__=='__main__':unittest.main()
