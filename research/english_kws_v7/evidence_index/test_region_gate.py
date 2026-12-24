import unittest
import numpy as np
from region_gate import gate_group
class GateTests(unittest.TestCase):
    def test_conservation(self):
        p=np.array([[.1,.3,.2,.4],[.2,.2,.1,.5]])
        x=np.log(p);y=gate_group(x,[1,2],[.2,1])
        np.testing.assert_allclose(np.exp(y).sum(1),1)
        np.testing.assert_allclose(np.exp(y)[0],[.5,.06,.04,.4])
        np.testing.assert_array_equal(y[1],x[1])
        np.testing.assert_allclose(y[:,1]-y[:,2],x[:,1]-x[:,2])
        np.testing.assert_array_equal(y[:,3],x[:,3])
    def test_zeros(self):
        x=np.array([[0.,-np.inf,-np.inf]])
        np.testing.assert_array_equal(gate_group(x,[1,2],[.1]),x)
    def test_invalid(self):
        x=np.log([[.2,.3,.5]])
        for ids,w in [([0,1],[.5]),([1,1],[.5]),([1],[0]),([1],[1.1]),([1],[float('nan')]),([1,3],[.5])]:
            with self.assertRaises(ValueError):gate_group(x,ids,w)
        with self.assertRaises(ValueError):gate_group(x+1,[1],[.5])
if __name__=='__main__':unittest.main()
