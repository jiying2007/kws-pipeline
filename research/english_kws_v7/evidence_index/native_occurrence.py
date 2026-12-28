"""Native C11 batch frame runner; same exact recurrence, no model or audio.
Build explicitly, then use a caller-owned state per independent prefix.
"""
import ctypes as c,subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from ctc_occurrence import automaton
class State(c.Structure):
 _fields_=[('states',c.c_size_t),('classes',c.c_size_t),('dest',c.POINTER(c.c_uint16)),('prev',c.POINTER(c.c_double)),('next',c.POINTER(c.c_double)),('accepted',c.c_double)]
def compile_native(path):
 p=Path(__file__).parent
 subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'ctc_occurrence_runtime.c'),'-lm','-o',str(path)],check=True)
 return path
@lru_cache(maxsize=4096)
def _dest(variants,classes):return automaton(variants,classes).astype(np.uint16)
class Runner:
 def __init__(self,path):
  self.lib=c.CDLL(str(path));self.lib.kws_occurrence_init.argtypes=[c.POINTER(State),c.c_size_t,c.c_size_t,c.POINTER(c.c_uint16),c.POINTER(c.c_double),c.POINTER(c.c_double)]
  self.lib.kws_occurrence_frames.argtypes=[c.POINTER(State),c.POINTER(c.c_double),c.c_size_t,c.POINTER(c.c_double)]
 def curve(self,logp,variants):
  x=np.asarray(logp,float)
  if x.ndim!=2 or x.shape[1]<2:raise ValueError("bad emission")
  return self.curve_table(x,_dest(tuple(sorted(set(map(tuple,variants)))),x.shape[1]))
 def curve_table(self,logp,dest):
  x=np.asarray(logp,float)
  if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all():raise ValueError("bad emission")
  T,C=x.shape;d0=np.asarray(dest);S=len(d0)
  if d0.shape!=(S,C-1)or not S or S>65535 or np.any(d0<0)or np.any(d0>S)or np.any(d0!=np.rint(d0)):raise ValueError("bad table")
  d=np.ascontiguousarray(d0,dtype=np.uint16);a=np.zeros((S,C));b=np.zeros_like(a);out=np.empty(T);s=State();ptr=lambda v:v.ctypes.data_as(c.POINTER(c.c_double))
  if self.lib.kws_occurrence_init(c.byref(s),S,C,d.ctypes.data_as(c.POINTER(c.c_uint16)),ptr(a),ptr(b)):raise ValueError("init")
  z=x-x.max(1,keepdims=True);p=np.ascontiguousarray(np.exp(z));p/=p.sum(1,keepdims=True)
  if self.lib.kws_occurrence_frames(c.byref(s),ptr(p),T,ptr(out)):raise ValueError("step")
  return out
 def probability(self,logp,variants):
  x=self.curve(logp,variants);return float(x[-1])if len(x)else 0.
