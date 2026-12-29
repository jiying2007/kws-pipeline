import ctypes as C,itertools,math,os,unittest,subprocess,tempfile
from pathlib import Path
import numpy as np
class TestEpsilon(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();p=Path(cls.tmp.name)/'lib.so';src=Path(__file__).with_name('ctc_recent_epsilon.c')
  subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src),'-o',str(p),'-lm'],check=True)
  cls.lib=C.CDLL(str(p));cls.lib.kws_recent_epsilon_scratch_bytes.restype=C.c_size_t;cls.s=C.create_string_buffer(cls.lib.kws_recent_epsilon_scratch_bytes());cls.f=cls.lib.kws_recent_completion_epsilon;cls.f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_uint16,C.c_void_p,C.POINTER(C.c_double)]
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def run_native(self,p,q,last,eps=1):
  x=np.ascontiguousarray(np.log(p),np.float32);q=np.array(q,np.uint16);a=C.c_double();rc=self.f(x.ctypes.data,*x.shape,q.ctypes.data,len(q),last,eps,self.s,C.byref(a));self.assertEqual(rc,0);return a.value
 def brute(self,p,q,last):
  total=0.
  for seq in itertools.product(range(p.shape[1]),repeat=len(p)):
   out=[];ends=[];prev=0
   for i,x in enumerate(seq):
    if x not in (0,1) and x!=prev:out.append(x);ends.append(i)
    prev=x
   if any(tuple(out[i:i+len(q)])==q and ends[i+len(q)-1]>=len(p)-last for i in range(len(out)-len(q)+1)):
    total+=math.prod(p[t,x]for t,x in enumerate(seq))
  return total
 def test_exhaustive(self):
  rng=np.random.default_rng(1255)
  for T in range(1,6):
   p=rng.random((T,5));p/=p.sum(1,keepdims=True)
   for q in [(2,),(2,3),(2,2),(3,2,3)]:
    for n in range(1,T+1):self.assertAlmostEqual(self.run_native(p,q,n),self.brute(p,q,n),places=6)
 def test_repeat_through_boundary(self):
  p=np.full((3,5),1e-6);p[np.arange(3),[2,1,2]]=1.;p/=p.sum(1,keepdims=True)
  self.assertGreater(self.run_native(p,(2,2),1),.999)
 def test_no_fake_other(self):
  p=np.full((3,5),1e-6);p[np.arange(3),[2,4,3]]=1.;p/=p.sum(1,keepdims=True)
  self.assertLess(self.run_native(p,(2,3),1),.001)
if __name__=='__main__':unittest.main()
