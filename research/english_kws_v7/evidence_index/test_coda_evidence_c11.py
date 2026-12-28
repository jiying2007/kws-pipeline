import unittest,tempfile,subprocess,ctypes as C
from pathlib import Path
import numpy as np
from coda_evidence import causal_features,delayed_local_gate
class State(C.Structure):_fields_=[('history',C.c_double*560),('accum',C.c_double*80),('clock',C.c_uint),('count',C.c_uint),('pending',C.c_uint)]
class TestCodaEvidenceC11(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();p=Path(__file__).parent;f=Path(cls.tmp.name)/'lib.so'
  subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'coda_evidence_c11.c'),'-lm','-o',str(f)],check=True);cls.L=C.CDLL(str(f));cls.L.kws_coda_init.argtypes=[C.POINTER(State),C.c_uint];cls.L.kws_coda_push.argtypes=[C.POINTER(State),C.POINTER(C.c_float),C.POINTER(C.c_double)];cls.L.kws_coda_logit.argtypes=[C.POINTER(C.c_double),C.POINTER(C.c_float),C.POINTER(C.c_float),C.POINTER(C.c_float),C.c_float,C.POINTER(C.c_double)];cls.L.kws_coda_gate.argtypes=[C.POINTER(C.c_uint64),C.POINTER(C.c_double),C.c_size_t,C.c_uint64,C.c_uint64,C.c_uint64,C.c_int,C.POINTER(C.c_double),C.POINTER(C.c_uint64)]
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def test_stream_features_logits(self):
  rng=np.random.default_rng(2);a=rng.normal(size=(19,80)).astype(np.float32);mu=rng.normal(size=320).astype(np.float32);sd=np.ones(320,np.float32);w=rng.normal(size=320).astype(np.float32);b=np.float32(.2)
  for clock in (10,40):
   s=State();self.assertEqual(self.L.kws_coda_init(C.byref(s),clock),0);out=np.zeros(320,np.float64);ret=[];scores=[]
   for x in a:
    q=self.L.kws_coda_push(C.byref(s),x.ctypes.data_as(C.POINTER(C.c_float)),out.ctypes.data_as(C.POINTER(C.c_double)))
    if q==1:
     ret.append(out.copy());y=C.c_double();self.assertEqual(self.L.kws_coda_logit(out.ctypes.data_as(C.POINTER(C.c_double)),*[k.ctypes.data_as(C.POINTER(C.c_float))for k in (mu,sd,w)],C.c_float(b),C.byref(y)),0);scores.append(y.value)
   ref=causal_features(a,clock);np.testing.assert_allclose(ret,ref,atol=1e-12);np.testing.assert_allclose(scores,np.clip((ref-mu)/sd,-8,8)@w+float(b),atol=1e-11)
 def test_gate(self):
  t=np.arange(1,8,dtype=np.uint64)*160;v=np.array([-3,-3,-3,1,3,-3,-3.],float);score=C.c_double();em=C.c_uint64()
  for present in (0,1):
   p=delayed_local_gate(640,t,v,160,160,bool(present));rc=self.L.kws_coda_gate(t.ctypes.data_as(C.POINTER(C.c_uint64)),v.ctypes.data_as(C.POINTER(C.c_double)),len(t),640,160,160,present,C.byref(score),C.byref(em));self.assertEqual(rc,1 if p['accept']else 2);self.assertAlmostEqual(score.value,p['score']);self.assertEqual(em.value,p['emission'])
  self.assertEqual(self.L.kws_coda_gate(t.ctypes.data_as(C.POINTER(C.c_uint64)),v.ctypes.data_as(C.POINTER(C.c_double)),len(t),1120,160,160,1,C.byref(score),C.byref(em)),0)
