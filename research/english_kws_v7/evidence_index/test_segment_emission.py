import unittest,numpy as np
from segment_emission import decode
class SegmentEmissionTest(unittest.TestCase):
    def test_exact(self):
        a=np.random.default_rng(6).normal(size=(4,3,3));paths=[]
        def walk(t,path,score):
            if t==4:paths.append((score,path));return
            for d in range(1,min(3,4-t)+1):
                for c in range(3):walk(t+d,path+[(t,t+d,c)],score+a[t+d-1,d-1,c])
        walk(0,[],0)
        y,p,path,z=decode(a);b=max(paths,key=lambda q:q[0]);self.assertEqual(path,b[1]);self.assertAlmostEqual(z,np.logaddexp.reduce([s for s,_ in paths]));self.assertAlmostEqual(p,b[0]-z);self.assertEqual(y,[c for _,_,c in path if c])
    def test_invalid(self):
        with self.assertRaises(ValueError):decode(np.zeros((2,3,1)))
        with self.assertRaises(ValueError):decode(np.full((2,3,2),np.nan))
if __name__=='__main__':unittest.main()
