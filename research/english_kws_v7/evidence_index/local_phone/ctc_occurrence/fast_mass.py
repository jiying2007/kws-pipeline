"""Optional host-only C accelerator for audit, no runtime integration."""
import ctypes as C
from pathlib import Path
import numpy as np
F=C.CDLL(str(Path(__file__).resolve().with_name('libctc_mass.so'))).ctc_mass
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
F.argtypes=[D,C.c_int,C.c_int,I,C.c_int,C.c_int,D];F.restype=C.c_int
def mass(p,q,blank=39):
 p=np.ascontiguousarray(p,dtype=np.float64);q=np.ascontiguousarray(q,dtype=np.int32);n,t,v=p.shape;out=np.empty((n,3))
 for i in range(n):
  rc=F(p[i],t,v,q,len(q),blank,out[i]);assert rc==0,rc
 return out
def score_windows(p,q,windows):
 out=np.empty((len(windows),3))
 for d in np.unique(windows[:,1]):
  ix=np.flatnonzero(windows[:,1]==d)
  out[ix]=mass(p[windows[ix,0,None]+np.arange(d)],q)
 return out
