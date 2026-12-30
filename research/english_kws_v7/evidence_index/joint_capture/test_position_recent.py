"""Native recent ordered-completion solver oracle check with exhaustive paths, no model data."""
import ctypes as C,itertools,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;L=C.CDLL(str(P/'libpositionrecent.so'));Ptr=C.c_void_p;pr=L.kws_recent_prepare;pr.argtypes=[Ptr,C.c_size_t,C.c_size_t,Ptr];fn=L.kws_recent_completion_prepared;fn.argtypes=[Ptr,C.c_size_t,C.c_size_t,Ptr,C.c_size_t,C.c_size_t,C.c_uint16,Ptr,C.POINTER(C.c_double)];L.kws_recent_prepared_scratch_bytes.restype=C.c_size_t;sc=C.create_string_buffer(L.kws_recent_prepared_scratch_bytes())
def exhaustive(p,query,last):
 T,K=p.shape;out=0.
 for path in itertools.product(range(K),repeat=T):
  prev=None;seq=[];hit=False;prob=1.
  for t,k in enumerate(path):
   prob*=p[t,k]
   if k and k!=prev:
    seq.append(k)
    if t>=T-last and tuple(seq[-len(query):])==tuple(query):hit=True
   prev=k
  if hit:out+=prob
 return out
class Test(unittest.TestCase):
 def test_exact(self):
  rng=np.random.default_rng(1280)
  for _ in range(12):
   lp=rng.normal(size=(4,3)).astype(np.float32);logp=np.ascontiguousarray(lp);p=np.exp(logp.astype(np.float64)-logp.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
   prepare=np.empty((4,4),np.float64);self.assertEqual(pr(logp.ctypes.data,4,3,prepare.ctypes.data),0)
   for q in ([1,2],[2,1],[1,1]):
    a=np.array(q,np.uint16)
    for recent in (1,2,4):
     x=C.c_double();self.assertEqual(fn(prepare.ctypes.data,4,3,a.ctypes.data,len(q),recent,0,sc,C.byref(x)),0)
     self.assertLess(abs(x.value-exhaustive(p,q,recent)),2e-7)
if __name__=='__main__':unittest.main()
