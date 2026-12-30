import ctypes as C
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
def delay8(x):return np.pad(x,(8,0))[:len(x)]
class Protect:
 def __init__(self,path=None):
  self.lib=C.CDLL(str(path or Path(__file__).resolve().parent/'libhighband.so'));i=ndpointer(np.int16,flags='C_CONTIGUOUS');self.lib.protect_highband.argtypes=[i,i,C.c_size_t,i]
 def apply(self,raw,enh):
  a=np.ascontiguousarray(raw,np.int16);b=np.ascontiguousarray(enh,np.int16)
  if a.ndim!=1 or b.shape!=a.shape:raise ValueError("shape")
  y=np.zeros_like(a);rc=self.lib.protect_highband(a,b,len(a),y)
  if rc:raise ValueError("C failure")
  return y
