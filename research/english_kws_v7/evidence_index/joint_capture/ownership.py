"""Physical frame ownership with fixed release-independent grid and common inset."""
import ctypes as C
import numpy as np
from pathlib import Path
class Recent:
    def __init__(self,lib):
        self.lib=C.CDLL(str(lib));self.f=self.lib.kws_recent_completion_prepared;self.f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.c_size_t,C.c_uint16,C.c_void_p,C.POINTER(C.c_double)]
        self.lib.kws_recent_prepared_scratch_bytes.restype=C.c_size_t;self.scratch=C.create_string_buffer(self.lib.kws_recent_prepared_scratch_bytes());self.calls=0
    def prepare(self,p,blank):
        p=np.asarray(p,np.float64)
        if p.ndim!=2 or not 0<=blank<p.shape[1] or not np.isfinite(p).all() or (p<0).any() or (p.sum(1)<=0).any():raise ValueError('invalid native posterior')
        a=p.copy();a[:,[0,blank]]=p[:,[blank,0]]
        return np.ascontiguousarray(np.c_[a,a.sum(1)])
    def mass(self,p,q,blank,owned):
        q=np.array(q,np.uint16)
        if not len(q) or (q==blank).any() or (q>=p.shape[1]-1).any():raise ValueError('native query')
        q[q==0]=blank # native token 0 becomes nonblank original blank index
        if (q==0).any() or not 0<owned<=len(p):raise ValueError('invalid owned interval')
        a=C.c_double();rc=self.f(p.ctypes.data,len(p),p.shape[1]-1,q.ctypes.data,len(q),owned,0,self.scratch,C.byref(a))
        if rc!=0:raise ValueError('recent native failure')
        self.calls+=1
        return a.value
class Persistent:
    def __init__(self,lib,classes,blank,q):
        self.lib=lib;self.lib.kws_owned_bytes.restype=C.c_size_t;self.lib.kws_owned_init.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t];self.lib.kws_owned_update.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
        self.state=C.create_string_buffer(lib.kws_owned_bytes());q=np.ascontiguousarray(q,np.uint16)
        rc=lib.kws_owned_init(self.state,classes,blank,q.ctypes.data,len(q))
        if rc!=0:raise ValueError('persistent init')
    def update(self,p):
        p=np.ascontiguousarray(p,np.float32);v=C.c_double();rc=self.lib.kws_owned_update(self.state,p.ctypes.data,len(p),C.byref(v))
        if rc!=0:raise ValueError('persistent update')
        return v.value

def owned_indices(centers,previous,watermark):
    c=np.asarray(centers)
    if c.ndim!=1 or not (np.diff(c)==320).all() or watermark<previous:raise ValueError('physical ownership')
    return np.flatnonzero((c>previous)&(c<=watermark))
