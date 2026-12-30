import ctypes as C
from numbers import Integral
import numpy as np
class AnyCompletion:
    def __init__(self,lib):
        self.lib=C.CDLL(str(lib));self.lib.kws_any_scratch_bytes.argtypes=[C.c_size_t,C.c_size_t,C.c_size_t];self.lib.kws_any_scratch_bytes.restype=C.c_size_t
        self.f=self.lib.kws_any_completion;self.f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_uint16,C.c_size_t,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)];self.scratch=np.empty(1,np.float64)
    def mass(self,p,blank,M,last,G):
        p=np.ascontiguousarray(p,np.float32)
        if p.ndim!=2 or not all(isinstance(x,Integral)for x in (blank,M,last,G)) or not 0<=blank<p.shape[1] or not 0<last<=len(p) or not 1<=M<=32 or not 0<=G<=128:raise ValueError('invalid input')
        n=self.lib.kws_any_scratch_bytes(p.shape[1],M,G)
        if n<=0:raise ValueError('invalid size')
        if self.scratch.nbytes<n:self.scratch=np.empty(n//8,np.float64)
        v=C.c_double()
        if self.f(p.ctypes.data,len(p),p.shape[1],blank,M,last,G,self.scratch.ctypes.data,self.scratch.nbytes,C.byref(v))!=0:raise ValueError('native completion failure')
        return v.value
def hybrid(gate,identity,blank):
    """Research intervention only: nonblank mass from gate, conditional
    nonblank identity from matched row. If identity has zero mass and gate
    positive, undefined rather than invent uniform acoustic evidence."""
    a=np.asarray(gate,np.float64);b=np.asarray(identity,np.float64)
    if a.shape!=b.shape or a.ndim!=2 or not 0<=blank<a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any()or(b<0).any()or(a.sum(1)<=0).any()or(b.sum(1)<=0).any():raise ValueError('invalid rows')
    a=a/a.sum(1,keepdims=True);b=b/b.sum(1,keepdims=True)
    mask=np.arange(a.shape[1])!=blank;g=a[:,mask].sum(1);h=b[:,mask].sum(1)
    if np.any((h==0)&(g>0)):raise ValueError('undefined identity')
    out=np.zeros_like(a);out[:,blank]=a[:,blank]
    out[:,mask]=b[:,mask]/np.where(h>0,h,1.)[:,None]*g[:,None]
    return np.ascontiguousarray(out,np.float32)
