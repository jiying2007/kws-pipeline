import unittest
import numpy as np
from query_proposal_features import proposal_features
class ProposalFeatureTests(unittest.TestCase):
    def test_complete_partial_and_foil(self):
        p=np.log(np.full((28,6),1/6,np.float32));q=[[1,2,3],[1,2,4]]
        def mass(p,z,n):return .2 if tuple(z)==(1,2,3) else .1
        f,x=proposal_features(p,q,mass,[.01,.02],[.1,.2]);self.assertEqual(f.shape,(2,13));self.assertAlmostEqual(float(x[0]),.2);self.assertGreater(f[0,8],0);self.assertLess(f[1,8],0);self.assertGreater(f[0,2],f[1,2])
    def test_no_invalid_mass(self):
        p=np.zeros((28,4),np.float32)
        with self.assertRaises(ValueError):proposal_features(p,[[1,2],[1,3]],lambda *a:float('nan'),[1,1],[1,1])
        with self.assertRaises(ValueError):proposal_features(p,[[0,2],[1,3]],lambda *a:0,[1,1],[1,1])
    def test_zero_mass_finite(self):
        f,x=proposal_features(np.zeros((1,4),np.float32),[[1,2],[1,3]],lambda *a:0,[1,1],[1,1]);self.assertTrue(np.isfinite(f).all());self.assertTrue(np.array_equal(x,[0,0]))
