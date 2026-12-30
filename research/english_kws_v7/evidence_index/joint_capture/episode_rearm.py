"""Causal threshold episodes; no future frames or label input."""
import ctypes as C
import numpy as np
from numbers import Integral
class Episode:
    def __init__(self,lib,n,required,period,group):
        if not all(isinstance(x,Integral) for x in (n,required,period,group)) or not 1<=n<=32 or not 1<=required<=255 or not 1<=period<2**64 or group not in (0,1):raise ValueError("invalid init")
        self.lib=C.CDLL(str(lib));self.lib.kws_arm_bytes.restype=C.c_size_t
        self.lib.kws_arm_init.argtypes=[C.c_void_p,C.c_size_t,C.c_uint,C.c_uint64,C.c_int]
        self.lib.kws_arm_step.argtypes=[C.c_void_p,C.c_uint64,C.c_void_p,C.c_void_p,C.POINTER(C.c_int)]
        self.state=C.create_string_buffer(self.lib.kws_arm_bytes());self.n=n
        if self.lib.kws_arm_init(self.state,n,required,period,group)!=0:raise ValueError('invalid init')
    def step(self,clock,margin):
        x=np.ascontiguousarray(margin,np.float64);why=np.empty(self.n,np.uint8);w=C.c_int()
        if x.shape!=(self.n,) or not isinstance(clock,Integral) or not 0<=clock<2**64 or self.lib.kws_arm_step(self.state,clock,x.ctypes.data,why.ctypes.data,C.byref(w))!=0:raise ValueError('invalid/missing release')
        return w.value,why
