import ctypes as C
import tempfile,subprocess,unittest
from pathlib import Path
import numpy as np
from event_count_loss import rearm
class TestEventPulseC11(unittest.TestCase):
    def test_real_c_contract(self):
        path=Path(__file__).resolve().parent;fp=C.POINTER(C.c_double)
        with tempfile.TemporaryDirectory()as d:
            f=str(Path(d)/'test.so')
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(path/'event_pulse_c11.c'),'-lm','-o',f],check=True)
            lib=C.CDLL(f);lib.kws_event_head_tick.argtypes=[fp,C.c_size_t,fp,fp,fp,fp,C.c_size_t,fp,fp,fp,fp]
            ptr=lambda x:x.ctypes.data_as(fp)
            rng=np.random.default_rng(877);x=rng.normal(size=8);mu=np.zeros(8);sd=np.ones(8);w1=rng.normal(size=(8,5));b1=np.zeros(5);w2=rng.normal(size=(5,2));b2=np.zeros(2);s=np.empty(5);o=np.empty(2)
            self.assertEqual(lib.kws_event_head_tick(ptr(x),8,ptr(mu),ptr(sd),ptr(w1),ptr(b1),5,ptr(w2),ptr(b2),ptr(s),ptr(o)),0)
            np.testing.assert_allclose(o,np.tanh(x@w1)@w2,atol=1e-12)
            lib.kws_event_compete.argtypes=[C.c_double,C.c_double,fp]
            self.assertEqual(lib.kws_event_compete(1.0,2.0,ptr(o)),0);self.assertEqual(o[0],-1.0)
            self.assertEqual(lib.kws_event_compete(2.0,1.0,ptr(o)),0);self.assertEqual(o[0],1.0)
            class State(C.Structure):_fields_=[('armed',C.c_int),('e',C.c_int),('b',C.c_int)]
            st=State();lib.kws_event_rearm_tick.argtypes=[C.POINTER(State),C.c_double,C.c_double];a=[-1,1,-1,1];b=[1,-1,1,-1];self.assertEqual([i for i,(x,y)in enumerate(zip(a,b))if lib.kws_event_rearm_tick(C.byref(st),x,y)==1],rearm(a,b).tolist())
