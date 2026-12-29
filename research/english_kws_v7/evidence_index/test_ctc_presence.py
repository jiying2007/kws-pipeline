import unittest,itertools
import numpy as np
from ctc_presence import CTCPresence
from numpy_native_trainability import logsoftmax
class PresenceTests(unittest.TestCase):
    def exact(self,p,paths,present):
        out=0.
        for raw in itertools.product(range(p.shape[1]),repeat=len(p)):
            y=tuple(k for i,k in enumerate(raw)if k and (not i or k!=raw[i-1]))
            hit=any(any(y[i:i+len(v)]==tuple(v)for i in range(len(y)))for v in paths)
            if hit==present:out+=float(np.prod(p[np.arange(len(p)),raw]))
        return out
    def test_enum_and_grad(self):
        z=np.random.default_rng(1).normal(size=(4,4));p=logsoftmax(z)
        for paths in ([[1,1]],[[1,2],[2,1]],[[1],[1,2]],[[1,2,1]]):
            m=CTCPresence(paths,4)
            masses=[]
            for event in (True,False):
                v,g=m.score_gradient(p,event);masses.append(np.exp(-v))
                self.assertAlmostEqual(np.exp(-v),self.exact(np.exp(p),paths,event),places=12)
                for i,k in ((0,0),(1,2),(3,3)):
                    a=z.copy();b=z.copy();a[i,k]+=1e-5;b[i,k]-=1e-5
                    d=(m.score_gradient(logsoftmax(a),event)[0]-m.score_gradient(logsoftmax(b),event)[0])/2e-5
                    self.assertAlmostEqual(g[i,k],d,places=7)
            self.assertAlmostEqual(sum(masses),1,places=12)
    def test_rare_event_and_repeats(self):
        p=logsoftmax(np.array([[0.,-30.,-11.],[0.,-30.,-11.],[0.,-30.,-11.]]))
        m=CTCPresence([[1,1]],3);loss,g=m.score_gradient(p)
        self.assertTrue(np.isfinite(loss));self.assertGreater(loss,50)
        with self.assertRaises(ValueError):m.score_gradient(p[:2])
        loss,g=m.score_gradient(p[:2],False);self.assertAlmostEqual(loss,0,places=12)
    def test_conditional_completion(self):
        from ctc_presence import CTCCompletion
        z=np.random.default_rng(9).normal(size=(4,4));p=logsoftmax(z)
        for full,pre in (([[1,2],[1,3]],[[1]]),([[1,1,2]],[[1,1]])):
            a=CTCCompletion(full,pre,4)
            den=self.exact(np.exp(p),pre,True);num=self.exact(np.exp(p),full,True)
            for complete,want in ((True,num/den),(False,(den-num)/den)):
                v,g=a.conditional_gradient(p,complete)
                self.assertAlmostEqual(np.exp(-v),want,places=11)
                for i,k in ((0,0),(2,2),(3,3)):
                    zz=z.copy();zz[i,k]+=1e-5;yy=z.copy();yy[i,k]-=1e-5
                    d=(a.conditional_gradient(logsoftmax(zz),complete)[0]-a.conditional_gradient(logsoftmax(yy),complete)[0])/2e-5
                    self.assertAlmostEqual(g[i,k],d,places=7)
        with self.assertRaises(ValueError):CTCCompletion([[1,2]],[[2]],4)
    def test_bounded_stream_prefix_parity(self):
        from ctc_presence import CTCCompletion,PresenceStream
        p=logsoftmax(np.random.default_rng(12).normal(size=(7,4)))
        for model in (CTCPresence([[1,1],[2,3]],4),CTCCompletion([[1,2],[1,3]],[[1]],4)):
            st=PresenceStream(model,len(p));old=0
            for i,row in enumerate(p,1):
                v=st.push(row);self.assertGreaterEqual(v['hit']+1e-12,old);old=v['hit']
                n=model.score_gradient(p[:i],False)[0];self.assertAlmostEqual(v['nohit'],np.exp(-n),places=12)
                if i>=2:
                    self.assertAlmostEqual(v['hit'],np.exp(-model.score_gradient(p[:i],True)[0]),places=12)
                    if isinstance(model,CTCCompletion):
                        self.assertAlmostEqual(v['conditional'],np.exp(-model.conditional_gradient(p[:i],True)[0]),places=12)
            with self.assertRaises(ValueError):st.push(p[0])
            st.reset();self.assertEqual(st.ticks,0);self.assertEqual(st.probabilities()['hit'],0)
    def test_cached_float32_normalization(self):
        from ctc_presence import PresenceStream
        p=logsoftmax(np.random.default_rng(19).normal(size=(220,7))).astype(np.float32)
        m=CTCPresence([[1,2,1,3]],7);s=PresenceStream(m,len(p))
        for row in p:v=s.push(row)
        l,g=m.score_gradient(p,True)
        self.assertAlmostEqual(v['hit'],np.exp(-l),places=12)
        self.assertAlmostEqual(v['hit']+v['nohit'],1,places=12)
        np.testing.assert_allclose(g.sum(1),0,atol=1e-10)
        # Grossly unnormalized inputs still fail closed.
        with self.assertRaises(ValueError):m.score_gradient(p+.01,True)
    def test_validation_and_all_symbols(self):
        for p in ([],[[0]],[[4]],[[1],[1]]):
            with self.assertRaises(ValueError):CTCPresence(p,4)
        p=logsoftmax(np.ones((4,3)));m=CTCPresence([[1,2]],3)
        self.assertAlmostEqual(np.exp(-m.score_gradient(p)[0]),self.exact(np.exp(p),[[1,2]],True),places=12)
if __name__=='__main__':unittest.main()
