import unittest,itertools,math,ctypes as C,subprocess,tempfile
from pathlib import Path
import numpy as np,torch
from phone_loop import span_evidence,OccupancyHead
P=Path(__file__).resolve().parent
def ref(p,q,prior,stay):
 n=len(p);C0=len(prior);A=np.diag(stay)+(1-stay)[:,None]*prior[None,:];den=0
 for seq in itertools.product(range(C0),repeat=n):
  a=prior[seq[0]]*p[0,seq[0]]
  for t in range(1,n):a*=A[seq[t-1],seq[t]]*p[t,seq[t]]
  den+=a
 # enumerate renewal graph states, including optional lead/trail silence, distinct state history for repeats
 labels=(0,)+tuple(q)+(0,);l=len(q);num=0
 for path in itertools.product(range(l+2),repeat=n):
  if path[0] not in (0,1) or path[-1]not in (l,l+1)or any(b-a not in(0,1)for a,b in zip(path,path[1:])):continue
  a=prior[labels[path[0]]]*p[0,labels[path[0]]]
  for t in range(1,n):
   i,j=path[t-1:t+1];a*=(stay[labels[i]]if i==j else(1-stay[labels[i]])*prior[labels[j]])*p[t,labels[j]]
  num+=a
 return num,den
class LoopTests(unittest.TestCase):
 def test_exhaustive_and_repeat(self):
  rng=np.random.default_rng(90);prior=np.array([.2,.4,.4]);stay=np.array([.5,.6,.7])
  for t in range(2,6):
   p=rng.dirichlet(np.ones(3),size=t)
   for q in ([1],[1,1],[1,2]):
    a,b=ref(p,q,prior,stay);lp=torch.tensor(np.log(p)[None],requires_grad=True);n,d=span_evidence(lp,torch.tensor([q]),torch.tensor([len(q)]),torch.tensor([t]),torch.tensor(prior),torch.tensor(stay))
    self.assertAlmostEqual(n.exp().item(),a,places=12);self.assertAlmostEqual(d.exp().item(),b,places=12);self.assertLessEqual(n.item(),d.item()+1e-10);(d-n).sum().backward();self.assertTrue(torch.isfinite(lp.grad).all())
 def test_batch_lengths(self):
  p=np.ones((2,6,3))/3;prior=torch.tensor([.2,.4,.4]);stay=torch.tensor([.5,.6,.7]);q=torch.tensor([[1,2],[1,0]])
  a,b=span_evidence(torch.tensor(np.log(p)),q,torch.tensor([2,1]),torch.tensor([6,4]),prior,stay)
  for j,l in enumerate((6,4)):
   n,d=span_evidence(torch.tensor(np.log(p[j:j+1,:l])),q[j:j+1,:2-j],torch.tensor([2-j]),torch.tensor([l]),prior,stay)
   self.assertAlmostEqual(a[j].item(),n.item(),places=12);self.assertAlmostEqual(b[j].item(),d.item(),places=12)
 def test_pure_silence(self):
  pr=torch.tensor([.4,.3,.3]);st=torch.tensor([.9,.6,.6]);p=torch.tensor([0.,-100.,-100.]).repeat(1,112,1);q=torch.tensor([[1,2]])
  n,d=span_evidence(p,q,torch.tensor([2]),torch.tensor([112]),pr,st);self.assertLess((n-d).item(),-180.)
 def test_head(self):
  m=OccupancyHead();lp,q,s=m(torch.randn(2,10,96));torch.testing.assert_close(lp.exp().sum(-1),torch.ones((2,10)))
 def test_native(self):
  rng=np.random.default_rng(42);pr=np.ascontiguousarray(rng.dirichlet(np.ones(40)),np.float64);st=np.ascontiguousarray(rng.uniform(.3,.9,40),np.float64);p=np.ascontiguousarray(rng.dirichlet(np.ones(40),size=80),np.float32);qs=[(1,2,1),(1,1),(39,4,8,14)]
  with tempfile.TemporaryDirectory()as td:
   for opt in ('-O0','-O2'):
    path=Path(td)/'loop.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',opt,'-shared','-fPIC',str(P/'phone_loop.c'),'-lm','-o',str(path)],check=True)
    lib=C.CDLL(str(path));f=lib.kws_loop_span;f.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_double),C.POINTER(C.c_double)]
    for q in qs:
     a=np.ascontiguousarray(q,np.uint16);n=C.c_double();d=C.c_double();self.assertEqual(f(p.ctypes.data,len(p),pr.ctypes.data,st.ctypes.data,a.ctypes.data,len(a),C.byref(n),C.byref(d)),0)
     An,Ad=span_evidence(torch.tensor(np.log(p)[None]),torch.tensor([q]),torch.tensor([len(q)]),torch.tensor([len(p)]),torch.tensor(pr),torch.tensor(st));self.assertAlmostEqual(n.value,An.item(),places=5);self.assertAlmostEqual(d.value,Ad.item(),places=5)
    # Inventory change must not change a query score; prefix scan vs full scan exact, width same.
    scan=lib.kws_loop_scan;scan.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p]
    def run(p,qs):
     stride=max(map(len,qs));a=np.zeros((len(qs),stride),np.uint16);l=np.array(list(map(len,qs)),np.uint16);w=np.array([24,40,56],np.uint16)
     for i,q in enumerate(qs):a[i,:len(q)]=q
     x=np.empty((len(p)//4,len(qs)),np.float32);y=np.empty_like(x);z=np.empty(x.shape,np.uint16)
     self.assertEqual(scan(p.ctypes.data,len(p),pr.ctypes.data,st.ctypes.data,a.ctypes.data,stride,l.ctypes.data,len(l),w.ctypes.data,len(w),x.ctypes.data,y.ctypes.data,z.ctypes.data),0)
     return x,y,z
    x,y,z=run(p,qs);a,b,c=run(p[:48],qs[:1]);np.testing.assert_array_equal(a,x[:12,:1]);np.testing.assert_array_equal(b,y[:12,:1]);np.testing.assert_array_equal(c,z[:12,:1])
if __name__=='__main__':unittest.main()
