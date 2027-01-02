import itertools,unittest,numpy as np
from ctc_mass import mass,released
def brute(p,q,b):
    a=np.zeros(3)
    for raw in itertools.product(range(p.shape[-1]),repeat=len(p)):
        w=np.prod([p[t,x]for t,x in enumerate(raw)])
        r=tuple(x for t,x in enumerate(raw) if x!=b and (t==0 or x!=raw[t-1]))
        a+=w*np.array([r==q,any(r[i:i+len(q)]==q for i in range(len(r)-len(q)+1)),not r])
    return a
class Test(unittest.TestCase):
    def test_fixtures(self):
        p=np.array([[[.4,.6]]*3]);np.testing.assert_allclose(mass(p,(0,),1),[[.688,.784,.216]]) # contains A is complement empty
        np.testing.assert_allclose(mass(p,(0,0),1),[[.096,.096,.216]])
    def test_random(self):
        rng=np.random.default_rng(1374)
        for t in (1,2,3,4,5):
            p=rng.dirichlet(np.ones(5),size=(2,t))
            for q in ((0,),(0,0),(0,1),(0,1,0),(2,1,2)):
                np.testing.assert_allclose(mass(p,q,4),[brute(x,q,4)for x in p],atol=1e-12)
    def test_c_parity(self):
        from fast_mass import mass as fast
        rng=np.random.default_rng(1374)
        for t in (1,2,5,20,80,200):
            for q in ((0,),(0,0),(1,2,1),(0,1,2,3,2,4)):
                p=rng.dirichlet(np.ones(40),size=(8,t))
                np.testing.assert_allclose(mass(p,q),fast(p,q),rtol=1e-10,atol=1e-12)
    def test_torch(self):
        import torch
        rng=np.random.default_rng(1374)
        for q in ((0,),(0,0),(0,1,0)):
            p=rng.dirichlet(np.ones(5),size=(3,8))
            a=torch.nn.functional.ctc_loss(torch.tensor(np.log(p)).transpose(0,1),torch.tensor([q]*3),torch.tensor([8]*3),torch.tensor([len(q)]*3),blank=4,reduction='none')
            np.testing.assert_allclose(mass(p,q,4)[:,0],np.exp(-a.numpy()),rtol=1e-10)
    def test_release(self):
        import sys
        sys.path.insert(0,'../v1373_factorial')
        from proposal import choose
        for n in (7,20,97,180):
            for k in (3,4,8):
                s=[];d=[]
                for l in (k*4,k*6,k*8,k*10):
                    for i in range(n-l+1):s.append(i);d.append(l)
                s=np.asarray(s);d=np.asarray(d)
                ix=choose(s,d,None,0)
                np.testing.assert_array_equal(released(n,k),np.c_[s[ix],d[ix]].reshape(-1,2))
if __name__=='__main__':unittest.main()
