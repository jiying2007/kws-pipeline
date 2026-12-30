import unittest,itertools,math,ctypes as C,subprocess,tempfile
from pathlib import Path
import numpy as np
from weighted_ctc import denominator,raw_num,scores
P=Path(__file__).resolve().parent
class Weighted(unittest.TestCase):
 def test_exhaustive(self):
  rng=np.random.default_rng(12);w=np.array([1.,.35,.65])
  for t in range(1,7):
   p=rng.dirichlet(np.ones(3),size=t);ref={};z=0.
   for a in itertools.product(range(3),repeat=t):
    q=tuple(c for i,c in enumerate(a)if c and(i==0 or c!=a[i-1]));v=math.prod(p[i,c]for i,c in enumerate(a));ref[q]=ref.get(q,0)+v;z+=v*math.prod(w[c]for c in q)
   self.assertAlmostEqual(math.exp(denominator(p,w)),z,places=12);self.assertAlmostEqual(denominator(p,np.ones(3)),0,places=12)
   for q,v in ref.items():
    if not q:continue
    n,b,d=scores(p,list(q),w);self.assertAlmostEqual(math.exp(n),v,places=12);self.assertLessEqual(b,d+1e-12)
 def test_repeat(self):
  p=np.array([[.001,.999],[.999,.001],[.001,.999]]);w=np.array([1.,.5])
  n,b,z=scores(p,[1,1],w);self.assertAlmostEqual(b-n,2*np.log(.5),places=12);self.assertAlmostEqual(np.exp(n),.999**3,places=12)
 def test_same_span(self):
  p=np.array([[.1,.5,.4],[.8,.1,.1],[.1,.4,.5]])
  n,b,z=scores(p,[1,2],[1,.2,.8]);n2,b2,z2=scores(p,[2,1],[1,.2,.8]);self.assertEqual(z,z2);self.assertAlmostEqual((n-z)-(n2-z2),n-n2);self.assertAlmostEqual(b-b2,n-n2)
 def test_native(self):
  rng=np.random.default_rng(27);w=np.array([1.,*rng.dirichlet(np.ones(39))],np.float64);p=np.array(rng.dirichlet(np.ones(40),size=80),np.float32)
  with tempfile.TemporaryDirectory()as td:
   for opt in ('-O0','-O2'):
    so=Path(td)/'x.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',opt,'-shared','-fPIC',str(P/'weighted_ctc.c'),'-lm','-o',str(so)],check=True);lib=C.CDLL(str(so));f=lib.kws_ctc_lm_span;f.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t]+[C.POINTER(C.c_double)]*3
    for q in ([1,1,2],[12,4,8],[2]):
     qq=np.array(q,np.uint16);a,b,z=C.c_double(),C.c_double(),C.c_double();self.assertEqual(f(p.ctypes.data,len(p),w.ctypes.data,qq.ctypes.data,len(q),C.byref(a),C.byref(b),C.byref(z)),0)
     ref=scores(p,q,w);np.testing.assert_allclose([a.value,b.value,z.value],ref,rtol=1e-10,atol=1e-9)
    fn=lib.kws_ctc_lm_scan;fn.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p]
    def run(p,qs):
     L=max(map(len,qs));q=np.zeros((len(qs),L),np.uint16);l=np.array(list(map(len,qs)),np.uint16);ww=np.array([24,40,56],np.uint16)
     for i,x in enumerate(qs):q[i,:len(x)]=x
     sp=np.full((len(p)//4,len(ww)),-.4,np.float32);sc=np.empty((len(p)//4,len(qs),4),np.float32);best=np.empty(sc.shape,np.uint16)
     self.assertEqual(fn(p.ctypes.data,len(p),w.ctypes.data,q.ctypes.data,L,l.ctypes.data,len(qs),ww.ctypes.data,len(ww),sp.ctypes.data,sc.ctypes.data,best.ctypes.data),0);return sc,best
    a,b=run(p,[[1,1,2],[3,4]]);c,d=run(p[:48],[[1,1,2]]);np.testing.assert_array_equal(a[:12,:1],c);np.testing.assert_array_equal(b[:12,:1],d)
if __name__=='__main__':unittest.main()
