import unittest,numpy as np
from edge_acoustic_probe import energy_span,edge_span,edge_features,fit_probe
class EdgeAcousticProbeTest(unittest.TestCase):
    def test_energy_and_fixed_edge(self):
        x=np.r_[np.zeros(320),np.full(3200,5000),np.zeros(640)]
        self.assertEqual(energy_span(x),(320,3520))
        self.assertEqual(edge_span((320,3520),True),(320,2720));self.assertEqual(edge_span((320,3520),False),(1120,3520))
    def test_feature_containment(self):
        x=np.round(10000*np.sin(np.arange(4000)*.12)).astype(np.int16);y=x.copy();y[2400:]=32767
        a=edge_features(x,0,2400);b=edge_features(y,0,2400)
        self.assertEqual(a.shape,(33,));np.testing.assert_array_equal(a,b)
    def test_fit_and_fail_silent(self):
        with self.assertRaises(ValueError):energy_span(np.zeros(1600))
        X=np.array([[-2,0],[-1,0],[1,0],[2,0]])
        mu,sd,w=fit_probe(X,np.array([-1,-1,1,1]));self.assertTrue(np.all(np.sign(np.c_[(X-mu)/sd,np.ones(4)]@w)==[-1,-1,1,1]))
if __name__=='__main__':unittest.main()
