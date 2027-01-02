import unittest,numpy as np
from outer import scan
class Test(unittest.TestCase):
 def test_scan(self):
    z=np.random.default_rng(9).normal(size=(9,8));q=[[1,2],[3,4]]
    v,s,l=scan(z,q,[4,6]);ref=[]
    for a,L in zip(s,l):
       b=a+L//2;ref.append([(z[a:b,x].mean()+z[b:a+L,y].mean())/2 for x,y in q])
    np.testing.assert_allclose(v,ref,atol=1e-12);self.assertEqual(len(v),10)
if __name__=='__main__':unittest.main()
