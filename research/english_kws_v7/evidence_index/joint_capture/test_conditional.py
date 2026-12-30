import ctypes as C,unittest,subprocess,tempfile,itertools
from pathlib import Path
import numpy as np,torch
from phone_loop import span_evidence
P=Path(__file__).resolve().parent
class Conditional(unittest.TestCase):
 def test_exact(self):
  p=np.array([[.3,.5,.2],[.1,.3,.6],[.6,.2,.2],[.4,.3,.3]]);pr=np.array([.2,.4,.4]);st=np.array([.6,.7,.5]);q=[1,2];labels=[0,*q,0];z=0
  for path in itertools.product(range(4),repeat=4):
   if path[0] not in (0,1)or path[-1]not in (2,3)or any(b-a not in (0,1)for a,b in zip(path,path[1:])):continue
   v=(pr[0]if not path[0]else 1-pr[0])*p[0,labels[path[0]]]
   for i in range(1,4):
    a,b=path[i-1:i+1];v*=(st[labels[a]]if a==b else 1-st[labels[a]])*p[i,labels[b]]
   z+=v
  lp=torch.tensor(np.log(p)[None],requires_grad=True);n,d=span_evidence(lp,torch.tensor([q]),torch.tensor([2]),torch.tensor([4]),torch.tensor(pr),torch.tensor(st),True);self.assertAlmostEqual(n.exp().item(),z,places=12);(d-n).sum().backward();self.assertTrue(torch.isfinite(lp.grad).all())
 def test_native_conditional(self):
  rng=np.random.default_rng(5);pr=np.array(rng.dirichlet(np.ones(40)),np.float64);st=np.array(rng.uniform(.4,.9,40),np.float64);x=np.array(rng.dirichlet(np.ones(40),size=112),np.float32);q=np.array([1,1,3,4],np.uint16);l=len(q)
  with tempfile.TemporaryDirectory()as td:
   path=Path(td)/'x.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-shared','-fPIC',str(P/'phone_loop.c'),'-lm','-o',str(path)],check=True);f=C.CDLL(str(path)).kws_loop_span_mode;f.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_double),C.POINTER(C.c_double),C.c_int]
   n=C.c_double();d=C.c_double();self.assertEqual(f(x.ctypes.data,len(x),pr.ctypes.data,st.ctypes.data,q.ctypes.data,l,C.byref(n),C.byref(d),1),0)
   a,b=span_evidence(torch.tensor(np.log(x)[None]),torch.tensor(q[None].astype(np.int64)),torch.tensor([l]),torch.tensor([len(x)]),torch.tensor(pr),torch.tensor(st),True)
   self.assertLess(abs(n.value-a.item()),1e-4);self.assertLess(abs(d.value-b.item()),1e-4)
if __name__=='__main__':unittest.main()
