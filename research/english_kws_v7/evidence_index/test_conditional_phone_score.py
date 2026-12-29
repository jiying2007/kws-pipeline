import unittest,numpy as np
from conditional_phone_score import score_loss
class ConditionalPhoneScoreTest(unittest.TestCase):
    def test_gradients(self):
        rng=np.random.default_rng(7);H=rng.normal(size=(8,4));p=np.repeat([0,1],4);y=np.tile([1,-1,1,-1],2);W=rng.normal(size=(2,4));b=rng.normal(size=2)
        for mode in (False,True):
            l,dh,dw,db,_=score_loss(H,p,y,W,b,mode)
            for x,g in [(H,dh),(W,dw),(b,db)]:
                for k in np.ndindex(x.shape):
                    v=x[k];x[k]=v+1e-6;a=score_loss(H,p,y,W,b,mode)[0];x[k]=v-1e-6;c=score_loss(H,p,y,W,b,mode)[0];x[k]=v
                    self.assertAlmostEqual((a-c)/2e-6,g[k],places=6)
    def test_invalid_order(self):
        with self.assertRaises(ValueError):score_loss(np.ones((4,2)),[0,0,0,0],[-1,1,1,-1],np.ones((1,2)),np.zeros(1),True)
if __name__=='__main__':unittest.main()
