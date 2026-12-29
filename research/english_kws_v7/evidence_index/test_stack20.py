import ctypes as C,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from causal_clock import stack_clock
class State(C.Structure):_fields_=[('prev',C.c_float*80),('cur',C.c_float*80),('used',C.c_uint)]
class TestStack20C11(unittest.TestCase):
    def test_exact_and_reset(self):
        with tempfile.TemporaryDirectory()as d:
            p=Path(__file__).resolve().parent;f=Path(d)/'s.so';subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'stack20.c'),'-o',str(f)],check=True);l=C.CDLL(str(f));F=C.POINTER(C.c_float);l.kws_stack20_init.argtypes=[C.POINTER(State)];l.kws_stack20_push.argtypes=[C.POINTER(State),F,F];s=State();x=np.random.default_rng(3).normal(size=(15,80)).astype(np.float32);a,_=stack_clock(x,20);o=np.zeros(160,np.float32);l.kws_stack20_init(C.byref(s));z=[]
            for row in x:
                n=l.kws_stack20_push(C.byref(s),row.ctypes.data_as(F),o.ctypes.data_as(F));self.assertIn(n,(0,1))
                if n:z.append(o.copy())
            np.testing.assert_array_equal(a,z);l.kws_stack20_init(C.byref(s));self.assertEqual(s.used,0);bad=np.full(80,np.nan,np.float32);self.assertEqual(l.kws_stack20_push(C.byref(s),bad.ctypes.data_as(F),o.ctypes.data_as(F)),-1);self.assertEqual(s.used,0)
if __name__=='__main__':unittest.main()
