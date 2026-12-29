import ctypes as C,itertools,math,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
class TestPrepared(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();p=Path(cls.tmp.name)/'lib.so';src=Path(__file__).with_name('ctc_recent_prepared.c')
  subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src),'-o',str(p),'-lm'],check=True);cls.lib=C.CDLL(str(p));cls.lib.kws_recent_prepared_scratch_bytes.restype=C.c_size_t;cls.buf=C.create_string_buffer(cls.lib.kws_recent_prepared_scratch_bytes());cls.prep=cls.lib.kws_recent_prepare;cls.prep.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p];cls.f=cls.lib.kws_recent_completion_prepared;cls.f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_uint16,C.c_void_p,C.POINTER(C.c_double)]
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def native(self,p,q,last,eps):
  x=np.ascontiguousarray(np.log(p),np.float32);a=np.empty((len(x),x.shape[1]+1),np.float64);self.assertEqual(self.prep(x.ctypes.data,*x.shape,a.ctypes.data),0);q=np.array(q,np.uint16);v=C.c_double();self.assertEqual(self.f(a.ctypes.data,*x.shape,q.ctypes.data,len(q),last,eps,self.buf,C.byref(v)),0);return v.value
 def brute(self,p,q,last,eps):
  total=0.
  for seq in itertools.product(range(p.shape[1]),repeat=len(p)):
   out=[];ends=[];prev=0
   for i,x in enumerate(seq):
    if x!=0 and x!=eps and x!=prev:out.append(x);ends.append(i)
    prev=x
   if any(tuple(out[i:i+len(q)])==q and ends[i+len(q)-1]>=len(p)-last for i in range(len(out)-len(q)+1)):
    total+=math.prod(p[t,x]for t,x in enumerate(seq))
  return total
 def test_exhaustive(self):
  rng=np.random.default_rng(1255)
  for T in range(1,6):
   p=rng.random((T,5));p/=p.sum(1,keepdims=True)
   for q in [(2,),(2,3),(2,2),(3,2,3)]:
    for n in range(1,T+1):
     for eps in (0,1):self.assertAlmostEqual(self.native(p,q,n,eps),self.brute(p,q,n,eps),places=6)
 def test_invalid(self):
  x=np.array([[-1.,float('nan')]],np.float32);a=np.empty((1,3),np.float64)
  self.assertNotEqual(self.prep(x.ctypes.data,*x.shape,a.ctypes.data),0)
if __name__=='__main__':unittest.main()
