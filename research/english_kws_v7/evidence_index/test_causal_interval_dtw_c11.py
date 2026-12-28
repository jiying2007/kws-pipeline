import ctypes as C, subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from causal_interval_dtw import interval_dtw
P=Path(__file__).parent
class State(C.Structure):
 _fields_=[('acc',C.POINTER(C.c_double)),('steps',C.POINTER(C.c_uint16)),('max_ticks',C.c_size_t),('template_len',C.c_size_t),('live',C.c_size_t)]
def load(path):
 a=C.CDLL(str(path));fp=C.POINTER(C.c_float);up=C.POINTER(C.c_uint16)
 a.kws_dtw_cells.argtypes=[C.c_size_t,C.c_size_t];a.kws_dtw_cells.restype=C.c_size_t
 a.kws_dtw_init.argtypes=[C.POINTER(State),C.POINTER(C.c_double),up,C.c_size_t,C.c_size_t,C.c_size_t];a.kws_dtw_reset.argtypes=[C.POINTER(State)];a.kws_dtw_push.argtypes=[C.POINTER(State),fp,C.c_size_t,fp,C.c_size_t];return a
def replay(lib,c,w):
 x=np.ascontiguousarray(c,np.float32);l=x.shape[1];st=State();acc=np.zeros(w*l,np.float64);steps=np.zeros(w*l,np.uint16);fp=C.POINTER(C.c_float)
 if lib.kws_dtw_init(C.byref(st),acc.ctypes.data_as(C.POINTER(C.c_double)),steps.ctypes.data_as(C.POINTER(C.c_uint16)),len(acc),w,l)!=0:raise ValueError('init')
 o=np.empty(w,np.float32);out=[]
 for q in x:
  if lib.kws_dtw_push(C.byref(st),q.ctypes.data_as(fp),l,o.ctypes.data_as(fp),w)!=0:raise RuntimeError('push')
  out.append(o.copy())
 return np.array(out)
class CausalIntervalDtwC11Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();f=Path(cls.tmp.name)/'libdtw.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC','-O2',str(P/'causal_interval_dtw_c11.c'),'-o',str(f)],check=True);cls.lib=load(f)
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def test_parity(self):
  for c in (np.random.default_rng(9).uniform(0,2,(40,13)),np.ones((9,7)),np.zeros((12,1))):
   w=8;y=replay(self.lib,c,w);r=interval_dtw(c.astype(np.float32),w);np.testing.assert_allclose(y,r,rtol=2e-6,atol=2e-6)
 def test_near_tie_accumulation(self):
  c=np.array([[.3,.4,.4,0,.4],[.3,1,.3,.3,.1],[0,.3,.3,.2,0],[1,.5,.3,.5,.1],[.2,1,.5,0,.2]],dtype=np.float32)
  y=replay(self.lib,c,5);r=interval_dtw(c,5);np.testing.assert_allclose(y,r,rtol=1e-7,atol=1e-7)
 def test_invalid_capacity(self):
  self.assertEqual(self.lib.kws_dtw_cells(0,5),0);self.assertEqual(self.lib.kws_dtw_cells(65535,2),0)
 def test_reject_nonfinite(self):
  with self.assertRaises(RuntimeError):replay(self.lib,[[float('nan')]],3)
