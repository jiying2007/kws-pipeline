import unittest,itertools
import numpy as np
from event_count_loss import loss_grad,rearm
class TestEventCountLoss(unittest.TestCase):
    def test_brute_probability_and_gradient(self):
        z=np.array([-.8,.2,.4,-.1,1.3]);windows=[[0,1],[3,4]]
        p=1/(1+np.exp(-z));expected=0.
        for w in windows:
            a,b=p[w];expected-=.25*np.log(a*(1-b)+(1-a)*b)
        expected-=.5*np.log(1-p[2])
        self.assertAlmostEqual(loss_grad(z,windows)[0],expected)
        for uniform in (False,True):
            l,g=loss_grad(z,windows,uniform);fd=[]
            for i in range(len(z)):
                e=np.eye(len(z))[i]*1e-5;fd.append((loss_grad(z+e,windows,uniform)[0]-loss_grad(z-e,windows,uniform)[0])/2e-5)
            np.testing.assert_allclose(g,fd,atol=1e-9)
    def test_blank_and_overlap(self):
        self.assertTrue(np.all(loss_grad([0.,0.],[])[1]>0))
        with self.assertRaises(ValueError):loss_grad([0.,0.],[[0],[0,1]])
    def test_rearm_close_and_persistent(self):
        np.testing.assert_array_equal(rearm([-1,1,-1,1], [1,-1,1,-1]),[1,3])
        np.testing.assert_array_equal(rearm([-1,1,1,1],[1,-1,1,-1]),[1])
        np.testing.assert_array_equal(rearm([-1,1,-1,1],[1,-1,-1,-1]),[1])

    def test_competing_gradient(self):
        from event_count_loss import competing_loss_grad
        z=np.array([[.1,.4],[-.3,.2],[.4,.5],[.8,-.5],[.2,.1]])
        e=[(0,[0,1]),(1,[3,4])];_,g=competing_loss_grad(z,e);fd=[]
        for i in range(z.size):
            a=np.eye(z.size)[i].reshape(z.shape)*1e-5
            fd.append((competing_loss_grad(z+a,e)[0]-competing_loss_grad(z-a,e)[0])/2e-5)
        np.testing.assert_allclose(g,np.array(fd).reshape(z.shape),atol=1e-9)
        with self.assertRaises(ValueError):competing_loss_grad(z,[(0,[0]),(1,[0])])

    def test_per_occurrence_not_global_count(self):
        good=np.array([5.,-5.,5.,-5.])
        bad=np.array([5.,5.,-5.,-5.])
        self.assertLess(loss_grad(good,[[0,1],[2,3]])[0],loss_grad(bad,[[0,1],[2,3]])[0])
        with self.assertRaises(ValueError):loss_grad(good,[[0,1],[1,2]])
