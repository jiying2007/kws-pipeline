import ctypes as C
import numpy as np
from numbers import Integral
class Consume:
    def __init__(self,lib):
        self.lib=C.CDLL(str(lib));self.f=self.lib.kws_consume_mass
        self.f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_uint16,C.c_void_p,C.c_size_t,C.c_size_t,C.c_size_t,C.c_int,C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
        self.lib.kws_consume_scratch_bytes.restype=C.c_size_t;self.lib.kws_consume_scratch_bytes.argtypes=[C.c_size_t,C.c_size_t]
        self.scratch=np.empty(self.lib.kws_consume_scratch_bytes(32,128)//8,np.float64)
    def mass(self,p,q,blank,last,gap,mode,prior=None):
        p=np.ascontiguousarray(p,np.float32)
        if any(not isinstance(x,Integral) for x in (blank,last,gap,mode)) or p.ndim!=2 or not 0<=blank<p.shape[1] or not 0<last<=len(p) or not 0<=gap<=128 or mode not in (0,1) or not 0<len(q)<=32 or any(not isinstance(x,Integral) or not 0<=x<p.shape[1] or x==blank for x in q):raise ValueError('invalid input')
        q=np.ascontiguousarray(q,np.uint16);v=C.c_double()
        ptr=None
        if prior is not None:
            prior=np.ascontiguousarray(prior,np.float32)
            if prior.shape!=(p.shape[1],):raise ValueError('prior shape')
            ptr=prior.ctypes.data
        if self.f(p.ctypes.data,len(p),p.shape[1],blank,q.ctypes.data,len(q),last,gap,mode,ptr,self.scratch.ctypes.data,self.scratch.nbytes,C.byref(v))!=0:raise ValueError('native gap failure')
        return v.value
