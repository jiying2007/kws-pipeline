import unittest,itertools
import numpy as np
from monotonic_query_match import monotone_score,bag_score,context_indices,binary_logistic,MonotoneStream
class TestMonotoneQueryMatch(unittest.TestCase):
    def test_exact_small_and_gradient(self):
        rng=np.random.default_rng(96);a=rng.normal(size=(5,3));v,g=monotone_score(a)
        rows=[]
        for breaks in itertools.combinations(range(1,5),2):
            y=np.repeat(np.arange(3),np.diff((0,*breaks,5)));rows.append(sum(a[t,k]for t,k in enumerate(y)))
        want=(np.logaddexp.reduce(rows)-np.log(len(rows)))/5;self.assertAlmostEqual(v,want,places=12)
        for t,k in ((0,0),(2,1),(4,2),(0,2)):
            x=a.copy();y=a.copy();x[t,k]+=1e-5;y[t,k]-=1e-5
            self.assertAlmostEqual(g[t,k],(monotone_score(x,False)-monotone_score(y,False))/2e-5,places=7)
        np.testing.assert_allclose(g.sum(1),np.ones(5)/5,atol=1e-12)
        self.assertEqual(monotone_score(a,False),v);self.assertNotAlmostEqual(v,monotone_score(a[:,::-1],False))
    def test_uniform_path_count_neutrality(self):
        for T,L in ((1,1),(4,1),(4,4),(20,5),(20,12)):
            v,g=monotone_score(np.full((T,L),2.5));self.assertAlmostEqual(v,2.5,places=12)
            self.assertAlmostEqual(g.sum(),1,places=12)
        with self.assertRaises(ValueError):monotone_score(np.zeros((2,3)))
    def test_stream_prefix_parity(self):
        a=np.random.default_rng(19).normal(size=(12,4));m=MonotoneStream(4,12)
        for t,row in enumerate(a,1):
            v=m.push(row)
            if t<4:self.assertIsNone(v)
            else:self.assertAlmostEqual(v,monotone_score(a[:t],False),places=12)
        with self.assertRaises(ValueError):m.push(a[0])
        m.reset();self.assertIsNone(m.push(a[0]))
    def test_bag_context_and_binary(self):
        a=np.arange(6).reshape(3,2);v,g=bag_score(a);self.assertEqual(v,2.5);self.assertAlmostEqual(g.sum(),1)
        p,c,n=context_indices([2,4,2],43);np.testing.assert_array_equal(c,[43,2,4,2,44]);np.testing.assert_array_equal(p,[45,43,2,4,2]);np.testing.assert_array_equal(n,[2,4,2,44,45])
        for y in (0,1):
            l,g=binary_logistic(.7,y);a=binary_logistic(.70001,y)[0];b=binary_logistic(.69999,y)[0];self.assertAlmostEqual(g,(a-b)/2e-5,places=7)
if __name__=='__main__':unittest.main()
