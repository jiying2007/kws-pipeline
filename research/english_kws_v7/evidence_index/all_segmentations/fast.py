import ctypes
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(P/'lattice_fast.so'));ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.tdt_mass.argtypes=[ptr,ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_int];lib.tdt_mass.restype=ctypes.c_double
def mass(b,l,d):
 b,l,d=map(lambda a:np.ascontiguousarray(a,dtype=np.float64),(b,l,d))
 if b.ndim!=2 or l.shape!=b.shape or d.ndim!=3 or d.shape[:2]!=b.shape:raise ValueError('shape')
 return lib.tdt_mass(b,l,d,b.shape[0],b.shape[1],d.shape[2])
