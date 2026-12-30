"""Portable C11 pool test, synthetic array only; no research corpus or checkpoint."""
import ctypes as C,unittest,subprocess,tempfile
from pathlib import Path
import numpy as np
from window_model import pooled_windows
P=Path(__file__).resolve().parent
class PoolParity(unittest.TestCase):
 def test_c11(self):
  rng=np.random.default_rng(19);x=np.ascontiguousarray(rng.normal(size=(240,96)).astype(np.float32))
  with tempfile.TemporaryDirectory()as td:
   for opt in ('-O0','-O2'):
    so=Path(td)/'pool.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror',opt,'-shared','-fPIC',str(P/'window_pool.c'),'-o',str(so)],check=True)
    f=C.CDLL(str(so)).kws_window_pool;f.argtypes=[C.c_void_p]+[C.c_size_t]*5+[C.c_void_p]
    for w in (24,40,56,72,96,112):
     for end in (w-1,239):
      a=pooled_windows(x,[end],[w])[0];b=np.empty_like(a);self.assertEqual(f(x.ctypes.data,*x.shape,end,w,8,b.ctypes.data),0);np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
    self.assertNotEqual(f(x.ctypes.data,*x.shape,0,24,8,b.ctypes.data),0)
if __name__=='__main__':unittest.main()
