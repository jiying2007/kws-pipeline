import unittest
import numpy as np
from delayed_occupancy import delayed_occupancy
from numpy_native_trainability import logsoftmax
class DelayTests(unittest.TestCase):
    def setUp(self):
        self.q=np.eye(3)[[0,0,1,0,2,0,0,0]]
        self.z=np.random.default_rng(11).normal(size=self.q.shape)
    def test_delay_and_support(self):
        z=np.full(self.q.shape,-8.);z[:,0]=8.
        z[4]=[-8.,8.,-8.];z[6]=[-8.,-8.,8.]
        v,g,d,r=delayed_occupancy(logsoftmax(z),self.q,(0,1,2))
        self.assertEqual(d,2);self.assertEqual(r['frames'],4);self.assertEqual(r['retained_nonblank_mass'],2)
        np.testing.assert_array_equal(g[:4],0);self.assertLess(v,1e-5)
    def test_grad(self):
        for delays in ((0,),(-2,),(2,),(0,1,2)):
            for u in (False,True):
                v,g,_,_=delayed_occupancy(logsoftmax(self.z),self.q,delays,uniform_time=u)
                for i,j in ((1,1),(3,2),(5,0),(7,2)):
                    a=self.z.copy();b=a.copy();a[i,j]+=1e-5;b[i,j]-=1e-5
                    aa=delayed_occupancy(logsoftmax(a),self.q,delays,uniform_time=u)[0]
                    bb=delayed_occupancy(logsoftmax(b),self.q,delays,uniform_time=u)[0]
                    self.assertAlmostEqual(g[i,j],(aa-bb)/2e-5,places=7)
    def test_late_occupancy_is_not_late_entry(self):
        from ctc_transition import entry_marginals
        p=np.log(np.tile([.1,.9],(3,1)))
        mass,entry=entry_marginals(p,[1])
        self.assertAlmostEqual(np.exp(mass),.918)
        np.testing.assert_allclose(np.exp(mass)*entry[:,0],[.819,.09,.009],rtol=0,atol=1e-12)
        # All valid late occupied paths: BBA, BAA, AAA (not ABA).
        self.assertAlmostEqual(.1*.1*.9+.1*.9*.9+.9*.9*.9,.819)
    def test_donor_transport(self):
        from delayed_occupancy import resample_occupancy
        q=np.eye(3)[[0,1,2]]
        v=resample_occupancy(q,5)
        np.testing.assert_array_equal(v[[0,2,4]],q)
        np.testing.assert_array_equal(v[1],[.5,.5,0])
        np.testing.assert_array_equal(v.sum(1),1)
        with self.assertRaises(ValueError):resample_occupancy(q*2,5)
        with self.assertRaises(ValueError):resample_occupancy(q,1)
    def test_reject_invalid(self):
        for args in ((self.q,(3,),2),(self.q,(0,),4),(self.q*2,(0,),2)):
            with self.assertRaises(ValueError):delayed_occupancy(logsoftmax(self.z),*args)
    def test_same_label_mass(self):
        for d in (-2,0,2):
            a=delayed_occupancy(logsoftmax(self.z),self.q,(d,))[3]
            self.assertEqual(a,{'frames':4,'nonblank_mass':2.,'retained_nonblank_mass':2.})
if __name__=='__main__':unittest.main()
