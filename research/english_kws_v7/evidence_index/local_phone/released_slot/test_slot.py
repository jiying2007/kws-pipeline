import unittest,numpy as np
from slot import readouts
class Test(unittest.TestCase):
 def test_identity(self):
    z=np.random.default_rng(1).normal(size=(30,40));q=[1,2,3];f=[1,4,3];s=2;L=21;b=s+np.arange(4)*L//3;score=lambda x:np.mean([z[a:h,p].mean()for a,h,p in zip(b,b[1:],x)])
    r=readouts(z,s,L,q,f,(10,15));self.assertAlmostEqual(r['bin']/len(q),score(q)-score(f))
 def test_no_overlap(self):
    z=np.zeros((30,40));r=readouts(z,2,18,[1,2,3],[4,2,3],(15,17));self.assertIsNone(r['overlap']);self.assertTrue(r['native_wholly_inside'])
 def test_outside(self):
    z=np.zeros((30,40));r=readouts(z,2,12,[1,2],[3,2],(15,17));self.assertIsNone(r['support_inside']);self.assertFalse(r['native_wholly_inside'])
 def test_mirrored(self):
    z=np.arange(30)[:,None]*np.array([[0.,1.,0.,0.]]);r=readouts(z,2,21,[0,1,2],[0,3,2],(12,17));self.assertAlmostEqual(r['center']+r['mirror'],2*r['bin'])
if __name__=='__main__':unittest.main()
