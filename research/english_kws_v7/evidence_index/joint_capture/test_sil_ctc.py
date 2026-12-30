import ctypes as C,itertools,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np,torch
from sil_ctc import SilCTC,variants,numerator,denominator

def collapse(s):return tuple(x for i,x in enumerate(s) if x and (i==0 or x!=s[i-1]))
P=Path(__file__).resolve().parent
class Contract(unittest.TestCase):
 def test_normalization(self):
  torch.manual_seed(2);lp,*_=SilCTC()(torch.randn(5,7,96))
  torch.testing.assert_close(lp.exp().sum(-1),torch.ones(5,7),atol=2e-7,rtol=2e-7)
 def test_exhaustive(self):
  # Enumerate four active symbols, including repeated phones and SIL.
  rng=np.random.default_rng(4);x=rng.dirichlet([2]*4,size=5);p=np.full((5,41),1e-30);p[:,[0,1,2,40]]=x
  w=np.r_[1.,np.full(40,.07)];w[1]=.39;w[2]=.26;w[40]=.13
  for q in ([1],[1,1],[1,2],[40]):
   vs={tuple(v) for v in ([[40]] if q==[40] else variants(q))}
   den=raw=weighted=0
   for a in itertools.product([0,1,2,40],repeat=5):
    c=collapse(a);v=np.prod(p[np.arange(5),a]);z=np.prod(w[list(c)])
    den+=v*z
    if c in vs:raw+=v;weighted+=v*z
   lp=torch.tensor(np.log(p))[None];n=torch.tensor([5]);W=torch.tensor(w)
   r,h=numerator(lp,n,[q],W);d=denominator(lp,n,W)
   np.testing.assert_allclose([r.item(),h.item(),d.item()],np.log([raw,weighted,den]),atol=1e-9)
   self.assertLessEqual(h.item(),d.item())
 def test_gradient_and_padding(self):
  torch.manual_seed(1);x=torch.randn(2,8,41,dtype=torch.double,requires_grad=True);n=torch.tensor([7,6]);w=torch.ones(41,dtype=torch.double)
  lp=x.log_softmax(-1);raw,weighted=numerator(lp,n,[[1,1],[40]],w);z=denominator(lp,n,w)
  torch.testing.assert_close(raw,weighted);torch.testing.assert_close(z,torch.zeros_like(z),atol=1e-12,rtol=0)
  (z-weighted).sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertEqual(x.grad[0,7:].abs().sum().item(),0);self.assertEqual(x.grad[1,6:].abs().sum().item(),0)
 def test_native(self):
  rng=np.random.default_rng(6);p=np.ascontiguousarray(rng.dirichlet(np.ones(41),size=12),np.float32);w=np.r_[1.,np.repeat(.025,40)];q=np.array([1,1,2],np.uint16)
  lp=torch.tensor(np.log(p),dtype=torch.double)[None];n=torch.tensor([12]);r,h=numerator(lp,n,[q.tolist()],torch.tensor(w));d=denominator(lp,n,torch.tensor(w))
  for opt in ('-O0','-O2'):
   with tempfile.TemporaryDirectory() as td:
    so=Path(td)/'x.so';subprocess.run(['gcc','-std=c11','-Wall','-Wextra','-Werror',opt,'-shared','-fPIC',str(P/'sil_ctc.c'),'-lm','-o',str(so)],check=True)
    lib=C.CDLL(str(so));f=lib.kws_sil_ctc_span;f.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t]+[C.POINTER(C.c_double)]*3
    a,b,z=C.c_double(),C.c_double(),C.c_double()
    self.assertEqual(f(p.ctypes.data,len(p),w.ctypes.data,q.ctypes.data,len(q),C.byref(a),C.byref(b),C.byref(z)),0)
    np.testing.assert_allclose([a.value,b.value,z.value],[r.item(),h.item(),d.item()],atol=1e-6)
    bad=np.array([40],np.uint16);self.assertEqual(f(p.ctypes.data,len(p),w.ctypes.data,bad.ctypes.data,len(bad),C.byref(a),C.byref(b),C.byref(z)),-1)
    scan=lib.kws_sil_ctc_scan;scan.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p]
    l=np.array([3],np.uint16);ww=np.array([8,12],np.uint16)
    def run(a):
      sc=np.empty((len(a)//4,1,2),np.float32);best=np.empty(sc.shape,np.uint16)
      self.assertEqual(scan(a.ctypes.data,len(a),w.ctypes.data,q.ctypes.data,3,l.ctypes.data,1,ww.ctypes.data,2,sc.ctypes.data,best.ctypes.data),0);return sc,best
    x,y=run(p);pp=np.concatenate([p,p]);xx,yy=run(pp);np.testing.assert_array_equal(x,xx[:len(x)]);np.testing.assert_array_equal(y,yy[:len(y)])
if __name__=='__main__':unittest.main()
