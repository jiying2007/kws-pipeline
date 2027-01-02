import unittest,itertools,numpy as np
from geometry import *
class Test(unittest.TestCase):
 def test_brute(self):
    z=np.random.default_rng(1).normal(size=(8,5));m=segment_matrix(z);q=[1,2,0];v=np.moveaxis(m[:,:,q],-1,0);a,p=dp(v,3)
    brute=max((sum(v[j,i,h]for j,(i,h)in enumerate(zip((0,)+cuts,cuts+(8,)))),cuts)for cuts in itertools.combinations(range(1,8),2))
    self.assertAlmostEqual(a,brute[0]);self.assertEqual(tuple(p[1:-1]),brute[1])
 def test_gap(self):
    z=np.zeros((8,4));z[0:2,0]=4;z[5:8,1]=4;out,meta=evaluate(z,[[0,2],[5,8]],[[0,1],[1,0]])
    self.assertEqual(meta['gaps'],3);self.assertEqual(out['support'][0],4);self.assertGreater(out['support'][0],out['midpoint'][0])
 def test_single(self):
    z=np.random.default_rng(4).normal(size=(7,40));o,_=evaluate(z,[[1,6]],[[2],[5]]);self.assertTrue(all(np.allclose(x,o['support']) for x in o.values()))
 def test_partition(self):
    z=np.random.default_rng(3).normal(size=(20,40));o,m=evaluate(z,[[1,3],[5,8],[14,19]],[[0,1,2],[3,2,1]])
    self.assertTrue(np.all(o['free']>=o['equal']-1e-8));self.assertEqual(m['bounds'][0],0);self.assertEqual(m['bounds'][-1],18)
 def test_invalid(self):
    with self.assertRaises(ValueError):midpoint([[1,4],[3,6]])
if __name__=='__main__':unittest.main()
