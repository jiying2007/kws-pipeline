"""Native maximal recent CTC alignment and frozen acoustic per-token summaries."""
import ctypes as C
from pathlib import Path
import numpy as np
class RecentAlignment:
 def __init__(self,lib):
  self.lib=C.CDLL(str(lib));self.fn=self.lib.kws_viterbi_recent
  ptr=C.c_void_p;self.fn.argtypes=[ptr,C.c_size_t,C.c_size_t,ptr,C.c_size_t,C.c_size_t,C.POINTER(C.c_double),ptr,ptr];self.fn.restype=C.c_int
 def solve(self,lp,query,recent=4):
  lp=np.ascontiguousarray(lp,dtype=np.float32);q=np.ascontiguousarray(query,dtype=np.uint16)
  if lp.ndim!=2 or q.ndim!=1:raise ValueError('shape')
  score=C.c_double();a=np.empty(len(q),np.int16);b=np.empty(len(q),np.int16);rc=self.fn(lp.ctypes.data,*lp.shape,q.ctypes.data,len(q),recent,C.byref(score),a.ctypes.data,b.ctypes.data)
  if rc==1:return None
  if rc!=0:raise ValueError('native viterbi')
  if np.any(a<0)or np.any(b<a)or np.any(a[1:]<=b[:-1]):raise ValueError('invalid alignment')
  return float(score.value),a.astype(int),b.astype(int)
 def summarize(self,x,lp,q,recent=4):
  """Forced hypothesis only. Retain absolute mismatch, token competitors, and span."""
  if len(x)!=len(lp)or x.ndim!=2:raise ValueError('shape')
  result=self.solve(lp,q,recent)
  if result is None:return None
  score,a,b=result;features=[]
  for j,k in enumerate(q):
   h=x[a[j]:b[j]+1];p=lp[a[j]:b[j]+1];v=p[:,k];non=p[:,1:].copy();non[:,k-1]=-np.inf
   # Mean selected code, peak absolute, mean relative to rival nonblank and blank.
   local=[float(v.max()),float(v.mean()),float((v-non.max(-1)).mean()),float((v-p[:,0]).mean()),float(np.log1p(len(v))),float(j/max(1,len(q)-1))]
   features.append(np.r_[h.mean(0),local])
  f=np.asarray(features,np.float32)
  span=int(b[-1]-a[0]+1);g=np.asarray([score/len(q),float(f[:,-6].mean()),float(f[:,-6].min()),float(f[:,-4].mean()),float(f[:,-4].min()),float(np.log1p(span/len(q))),float((span-sum(b-a+1))/span)],np.float32)
  return f,g,a,b
