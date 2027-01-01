import itertools,unittest,numpy as np
from evidence import ordered
from observer import crops
class Test(unittest.TestCase):
 def test_ordered(self):
  rng=np.random.default_rng(5)
  for n in range(2,8):
   for u in range(1,n+1):
    p=rng.uniform(.01,.8,(n,3));q=[i%3 for i in range(u)]
    paths=[np.prod([p[t,k]for t,k in zip(ts,q)])for ts in itertools.combinations(range(n),u)]
    self.assertAlmostEqual(ordered(np.log(p),q),np.log(np.mean(paths))/u,places=12)
 def test_null(self):
  self.assertAlmostEqual(ordered(np.full((17,40),np.log(.025)),[1,2,2,3]),np.log(.025),places=12)
  self.assertIsNone(ordered(np.zeros((2,40)),[1,2,3]))
 def test_crop(self):
  y=np.arange(20000,dtype=np.int16);r={'span':[9000,11000],'mark_offset':3200}
  x,z,(a,b,s,e)=crops(y,r);self.assertEqual(len(x),len(z));self.assertEqual(b-a,e-s);self.assertLess(e,a);np.testing.assert_array_equal(x[3200:-3200],y[a:b]);np.testing.assert_array_equal(z[3200:-3200],y[s:e])
  self.assertIsNone(crops(y,{'span':[0,1000],'mark_offset':0}))
if __name__=='__main__':unittest.main()
