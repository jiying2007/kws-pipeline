"""Plain ctypes parity wrapper for C11 ring state."""
from pathlib import Path
import ctypes as C,numpy as np
P=Path(__file__).resolve().parent
def runtime(e,Q):
    f=C.CDLL(str(P/'libbottleneck.so'));f.bn_state_bytes.restype=C.c_uint;dp=C.POINTER(C.c_double);ip=C.POINTER(C.c_uint)
    f.bn_init.argtypes=[C.c_void_p,C.c_uint,ip,ip];f.bn_step.argtypes=[C.c_void_p,dp,dp]
    lens=np.array([len(q)for q in Q],np.uint32);qs=np.zeros((len(Q),8),np.uint32)
    for i,q in enumerate(Q):qs[i,:len(q)]=q
    state=C.create_string_buffer(f.bn_state_bytes());assert f.bn_init(state,len(Q),lens.ctypes.data_as(ip),qs.ctypes.data_as(ip))==0
    e=np.ascontiguousarray(e,np.float64);out=np.empty((len(e),len(Q)),np.float64)
    for j,row in enumerate(e):
        if f.bn_step(state,row.ctypes.data_as(dp),out[j].ctypes.data_as(dp))!=0:raise ValueError('C stream')
    return out,f.bn_state_bytes()
