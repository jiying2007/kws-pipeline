import ctypes as C,itertools,math,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();p=Path(cls.tmp.name)/'lib.so';d=Path(__file__).parent
  subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(d/'ctc_recent_prepared.c'),str(d/'ctc_exact_prepared.c'),'-o',str(p),'-lm'],check=True)
  cls.l=C.CDLL(str(p));cls.p=cls.l.kws_recent_prepare;cls.p.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p];cls.f=cls.l.kws_ctc_exact_prepared;cls.f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def run_ctc(self,p,q):
  x=np.ascontiguousarray(np.log(p),np.float32);a=np.empty((len(x),x.shape[1]+1),np.float64);self.assertEqual(self.p(x.ctypes.data,*x.shape,a.ctypes.data),0);q=np.array(q,np.uint16);v=C.c_double();self.assertEqual(self.f(a.ctypes.data,*x.shape,q.ctypes.data,len(q),C.byref(v)),0);return v.value
 def test_brute(self):
  rng=np.random.default_rng(1255)
  for n in range(1,6):
   p=rng.random((n,4));p/=p.sum(1,keepdims=True)
   for q in [(1,),(1,2),(2,2),(1,2,3)]:
    total=0.
    for seq in itertools.product(range(4),repeat=n):
     out=[];pr=0
     for x in seq:
      if x and x!=pr:out.append(x)
      pr=x
     if tuple(out)==q:total+=math.prod(p[t,x]for t,x in enumerate(seq))
    v=self.run_ctc(p,q)
    if total:self.assertAlmostEqual(math.exp(v),total,places=6)
    else:self.assertEqual(v,-math.inf)
 def test_impossible(self):
  self.assertEqual(self.run_ctc(np.full((2,3),1/3),(1,1)),-math.inf)
if __name__=='__main__':unittest.main()
