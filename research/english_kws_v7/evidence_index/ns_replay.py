"""Caller-owned pinned Audio Pipeline NS-only replay, fixed 160-sample clocks."""
import ctypes as C
from pathlib import Path
import numpy as np
class Config(C.Structure):
 _fields_=[('sample_rate_hz',C.c_uint32),('floor_gain',C.c_float)]
class Result(C.Structure):
 _fields_=[('noise_rms_dbfs',C.c_float),('speech_probability',C.c_float),('residual_echo_gain',C.c_float),('frequency_res_active',C.c_uint8)]
class NS:
 def __init__(self,library,floor=.18):
  self.lib=C.CDLL(str(Path(library).resolve()))
  L=self.lib;L.ap_module_ns_state_size.restype=C.c_size_t
  L.ap_module_ns_init.argtypes=[C.c_void_p,C.c_size_t,C.POINTER(Config),C.POINTER(C.c_void_p)]
  L.ap_module_ns_process.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_int,C.c_int,C.POINTER(Result)]
  self.bytes=L.ap_module_ns_state_size();self.owner=C.create_string_buffer(self.bytes+15);self.pointer=C.c_void_p((C.addressof(self.owner)+15)&~15);self.module=C.c_void_p()
  cfg=Config(16000,floor)
  if L.ap_module_ns_init(self.pointer,self.bytes,C.byref(cfg),C.byref(self.module))!=0:raise RuntimeError('NS init')
 def push(self,block):
  x=np.ascontiguousarray(block,np.float32)
  if x.shape!=(160,) or not np.isfinite(x).all():raise ValueError('bad block')
  y=np.empty(160,np.float32);r=Result()
  if self.lib.ap_module_ns_process(self.module,2,x.ctypes.data,None,y.ctypes.data,160,0,0,0,C.byref(r))!=0:raise RuntimeError('NS process')
  if not np.isfinite(y).all() or r.frequency_res_active or r.residual_echo_gain!=1:raise RuntimeError('non-NS processing')
  return y
 def run(self,x):
  if len(x)%160:raise ValueError('incomplete block')
  return np.concatenate([self.push(a)for a in np.asarray(x,np.float32).reshape(-1,160)])
def delayed_bypass(x,delay=160):
 return np.pad(np.asarray(x), (delay,0))[:len(x)]
def aligned_pcm(y,delay=160):
 """Physical content indexed after measured delay. Caller must account for wall-clock availability."""
 return np.clip(np.rint(np.asarray(y[delay:])*32768),-32768,32767).astype(np.int16)
def available_cut(cut,delay=160,block=160):
 return ((cut+delay+block-1)//block)*block
