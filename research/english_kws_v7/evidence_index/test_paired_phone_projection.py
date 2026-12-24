import unittest,numpy as np
from paired_phone_projection import paired_basis,random_basis,remove_subspace
class ProjectionTests(unittest.TestCase):
    def test_matched_rank(self):
        a=np.array([[3.,1.,2.],[2.,2.,3.],[1.,3.,4.]])
        b=a+np.array([[1.,0.,0.],[2.,0.,0.],[-1.,0.,0.]])
        q,s=paired_basis(a,b,1)
        np.testing.assert_allclose(remove_subspace(a,q),remove_subspace(b,q))
        np.testing.assert_allclose(remove_subspace(a,q)[:,1:],a[:,1:])
        self.assertGreater(s[0],0)
    def test_random(self):
        q=random_basis(12,3,42)
        np.testing.assert_allclose(q,random_basis(12,3,42))
        a=np.random.default_rng(3).normal(size=(2,12))
        x=remove_subspace(a,q);np.testing.assert_allclose(x@q,0,atol=1e-12)
        np.testing.assert_allclose(x,remove_subspace(x,q))
    def test_invalid(self):
        with self.assertRaises(ValueError):paired_basis(np.ones((3,2)),np.ones((3,2)),1)
        with self.assertRaises(ValueError):paired_basis(np.ones((3,2)),np.ones((3,3)),1)
        with self.assertRaises(ValueError):remove_subspace(np.ones((1,2)),np.ones((2,1)))
if __name__=='__main__':unittest.main()
