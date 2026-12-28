import unittest
import numpy as np
from query_proposal_head import proposal_odds
class ProposalHeadTests(unittest.TestCase):
    def test_logistic(self):
        x=np.zeros((4,13),np.float32);x[:,0]=1;w=np.zeros((1,13),np.float32);w[0,0]=1
        np.testing.assert_allclose(proposal_odds(x,np.zeros(13),np.ones(13),{'net.weight':w,'net.bias':np.zeros(1)}),np.exp(1),rtol=1e-6)
    def test_mlp(self):
        w={'net.0.weight':np.zeros((2,13)),'net.0.bias':np.ones(2),'net.2.weight':np.ones((1,2)),'net.2.bias':np.zeros(1)}
        np.testing.assert_allclose(proposal_odds(np.zeros((3,2,13)),np.zeros(13),np.ones(13),w),np.exp(2*np.tanh(1)),rtol=1e-6)
    def test_bad_weights(self):
        with self.assertRaises(ValueError):proposal_odds(np.zeros(13),np.zeros(13),np.zeros(13),{})
        with self.assertRaises(ValueError):proposal_odds(np.zeros(13),np.zeros(13),np.ones(13),{'net.weight':np.zeros((1,12)),'net.bias':np.zeros(1)})
