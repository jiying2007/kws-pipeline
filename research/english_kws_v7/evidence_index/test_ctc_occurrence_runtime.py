import ctypes as c,unittest,tempfile,subprocess
from pathlib import Path
import numpy as np
from ctc_occurrence import automaton,occurrence_curve
class State(c.Structure):
 _fields_=[('states',c.c_size_t),('classes',c.c_size_t),('dest',c.POINTER(c.c_uint16)),('prev',c.POINTER(c.c_double)),('next',c.POINTER(c.c_double)),('accepted',c.c_double)]
def setup(path):
 p=Path(__file__).parent;subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'ctc_occurrence_runtime.c'),'-lm','-o',str(path)],check=True)
 d=c.CDLL(str(path));d.kws_occurrence_init.argtypes=[c.POINTER(State),c.c_size_t,c.c_size_t,c.POINTER(c.c_uint16),c.POINTER(c.c_double),c.POINTER(c.c_double)]
 d.kws_occurrence_step.argtypes=[c.POINTER(State),c.POINTER(c.c_double),c.POINTER(c.c_double)];return d
def run(lib,x,q):
 T,C=x.shape;d=automaton(q,C).astype(np.uint16);S=len(d);a=np.zeros((S,C));b=np.zeros_like(a);s=State();ptr=lambda v:v.ctypes.data_as(c.POINTER(c.c_double))
 if lib.kws_occurrence_init(c.byref(s),S,C,d.ctypes.data_as(c.POINTER(c.c_uint16)),ptr(a),ptr(b)):raise ValueError('init')
 z=x-x.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);out=[]
 for row in p:
  y=c.c_double()
  if lib.kws_occurrence_step(c.byref(s),ptr(row),c.byref(y)):raise ValueError('step')
  out.append(y.value)
 return np.asarray(out),int(a.nbytes+b.nbytes+d.nbytes+c.sizeof(State))
class CtcOccurrenceRuntimeTests(unittest.TestCase):
 def test_parity(self):
  with tempfile.TemporaryDirectory()as tmp:
   lib=setup(Path(tmp)/'libocc.so');rng=np.random.default_rng(1141)
   for C in (3,43,127):
    x=rng.normal(size=(100,C));q=[(1,2),(2,2)]
    a,_=run(lib,x,q);np.testing.assert_allclose(a,occurrence_curve(x,q),rtol=1e-12,atol=1e-12)
 def test_probability_invalid(self):
  with tempfile.TemporaryDirectory()as tmp:
   lib=setup(Path(tmp)/'libocc.so');s=State();q=np.zeros((1,2),np.uint16);a=np.zeros(3);b=a.copy();ptr=lambda x:x.ctypes.data_as(c.POINTER(c.c_double))
   self.assertEqual(lib.kws_occurrence_init(c.byref(s),1,3,q.ctypes.data_as(c.POINTER(c.c_uint16)),ptr(a),ptr(b)),0)
   y=c.c_double();self.assertEqual(lib.kws_occurrence_step(c.byref(s),ptr(np.array([.3,.3,.3])),c.byref(y)),-1)
if __name__=='__main__':unittest.main()
