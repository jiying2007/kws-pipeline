"""C harness and reference for bounded frozen noise-prefix ANC."""
import ctypes as C
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
class ANC:
 def __init__(self,path=None):
  self.lib=C.CDLL(str(path or Path(__file__).resolve().parent/'libdeferred.so'))
  i=ndpointer(np.int16,flags='C_CONTIGUOUS');d=ndpointer(np.float64,flags='C_CONTIGUOUS')
  self.lib.anc_fit.argtypes=[i,C.c_size_t,d];self.lib.anc_apply.argtypes=[i,C.c_size_t,d,C.c_double,C.c_size_t,i]
 def fit(self,x,stop):
  x=np.ascontiguousarray(x,dtype=np.int16)
  if x.ndim!=2 or x.shape[1]!=2 or not isinstance(stop,(int,np.integer)) or not 18<=stop<=len(x):raise ValueError("bad fit input")
  w=np.zeros(9);rc=self.lib.anc_fit(x,stop,w)
  if rc:raise ValueError(f"fit failed: {rc}")
  return w
 def apply(self,x,w,strength,stop=0):
  x=np.ascontiguousarray(x,dtype=np.int16);w=np.ascontiguousarray(w,np.float64)
  if x.ndim!=2 or x.shape[1]!=2 or w.shape!=(9,) or not isinstance(stop,(int,np.integer)) or not 0<=stop<=len(x):raise ValueError("bad apply input")
  y=np.zeros(len(x),np.int16);rc=self.lib.anc_apply(x,len(x),w,strength,stop,y)
  if rc:raise ValueError(f"apply failed: {rc}")
  return y
def reference(x,stop):
 x=x.astype(float)/32768;d=(x[:,0]-x[:,1])/2;y=x.mean(1)
 D=np.lib.stride_tricks.sliding_window_view(d[:stop],9)[:,::-1];v=y[4:stop-4];a=D.T@D;w=np.linalg.solve(a+np.eye(9)*(.02*np.trace(a)/9+1e-6),D.T@v);return w/max(1.,sum(abs(w)))
def delay4(x):return np.pad(x,(4,0))[:len(x)]
def spatial_delay(x,d):
 # Offline scene synthesis only; fixed 49-tap fractional propagation filter.
 k=np.arange(-24,25);h=np.sinc(k-d)*np.hanning(49);h/=h.sum();return np.convolve(x,h,'same')
