import unittest,numpy as np,torch
from candidate import cube,Identity
from outer import scan
class Test(unittest.TestCase):
 def test_parity(self):
    z=np.random.default_rng(5).normal(size=(30,40));q=[[1,2,3],[4,2,3]];v,s,d=scan(z,q,[12,18]);f,m=cube(z,s,d,q)
    np.testing.assert_allclose((f[...,0]*m).sum(-1)/m.sum(-1),v,atol=1e-6)
    model=Identity();x,_=model(torch.tensor(f),torch.tensor(m),torch.zeros(7),torch.ones(7));np.testing.assert_allclose(x.detach().numpy(),v,atol=1e-6)
 def test_prefix(self):
    z=np.random.default_rng(4).normal(size=(30,40));q=[[1,2,3],[4,2,3]];s=np.array([3,5]);d=np.array([12,15]);f,m=cube(z,s,d,q)
    for j in range(len(s)):a,b=cube(z[:s[j]+d[j]],s[j:j+1],d[j:j+1],q);np.testing.assert_array_equal(a[0],f[j]);np.testing.assert_array_equal(b[0],m[j])
if __name__=='__main__':unittest.main()
