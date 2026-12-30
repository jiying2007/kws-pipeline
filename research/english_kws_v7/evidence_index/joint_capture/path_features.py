"""Reusable CTC exact recent completion + max-alignment feature contract."""
import ctypes as C,math
from pathlib import Path
import numpy as np
from alignment import RecentAlignment
class PathFeatures:
 def __init__(self,viterbi_lib,recent_lib):
  self.align=RecentAlignment(viterbi_lib);self.lib=C.CDLL(str(recent_lib));ptr=C.c_void_p
  self.pr=self.lib.kws_recent_prepare;self.pr.argtypes=[ptr,C.c_size_t,C.c_size_t,ptr]
  self.fn=self.lib.kws_recent_completion_prepared;self.fn.argtypes=[ptr,C.c_size_t,C.c_size_t,ptr,C.c_size_t,C.c_size_t,C.c_uint16,ptr,C.POINTER(C.c_double)]
  self.lib.kws_recent_prepared_scratch_bytes.restype=C.c_size_t;self.scratch=C.create_string_buffer(self.lib.kws_recent_prepared_scratch_bytes());self.paths=0;self.alignments=0
 def prepare(self,p):
  p=np.ascontiguousarray(p,np.float32);out=np.empty((len(p),p.shape[1]+1),np.float64)
  if self.pr(p.ctypes.data,*p.shape,out.ctypes.data):raise ValueError('CTC prepare')
  return out
 def recent(self,prep,q,recent=4):
  seq=np.ascontiguousarray(q,np.uint16);prep=np.ascontiguousarray(prep,np.float64);v=C.c_double()
  if self.fn(prep.ctypes.data,len(prep),prep.shape[1]-1,seq.ctypes.data,len(seq),min(recent,len(prep)),0,self.scratch,C.byref(v)):raise ValueError('CTC recent')
  self.paths+=1
  return math.log(v.value)/len(seq)if v.value>0 else -1000.
 def query(self,x,p,prep,q,recent=4):
  z=self.recent(prep,q,recent);self.alignments+=1;r=self.align.summarize(x,p,q,recent)
  if r is None:return None,z
  f,g,a,b=r;return (f,np.r_[g,np.clip(z,-100,0)].astype(np.float32)),z
