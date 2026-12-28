import unittest
import numpy as np
from query_match_head import init_head,score
class TestQueryMatchHead(unittest.TestCase):
    def test_gradient(self):
        x=np.random.default_rng(3).normal(size=(9,5));p=init_head(5);q=[2,4,3]
        for k in ('path','bag'):
            v,g,h=score(x,q,p,k,True)
            self.assertAlmostEqual(v,score(x,q,p,k,False)[0],places=12)
            for name,ix in [('A',(0,2)),('E',(2,2)),('P',(43,2)),('N',(4,2)),('bias',(0,))]:
                a={j:z.copy()for j,z in p.items()};b={j:z.copy()for j,z in p.items()};a[name][ix]+=1e-5;b[name][ix]-=1e-5
                self.assertAlmostEqual(g[name][ix],(score(x,q,a,k,False)[0]-score(x,q,b,k,False)[0])/2e-5,places=6)
            a=x.copy();b=x.copy();a[2,1]+=1e-5;b[2,1]-=1e-5
            self.assertAlmostEqual(h[2,1],(score(a,q,p,k,False)[0]-score(b,q,p,k,False)[0])/2e-5,places=6)
    def test_unreachable_explicit(self):
        x=np.ones((3,5));p=init_head(5);self.assertEqual(score(x,[1,2,3],p,'path',True),(-12.,None,None))
if __name__=='__main__':unittest.main()
