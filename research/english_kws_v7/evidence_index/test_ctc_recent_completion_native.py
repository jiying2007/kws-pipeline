import unittest,subprocess,tempfile,ctypes,shutil
from pathlib import Path
import numpy as np
from ctc_recent_completion import recent_completion_batch
class NativeRecentCompletionTests(unittest.TestCase):
 def test_native_reference(self):
  cc=shutil.which('gcc')or shutil.which('clang')
  if not cc:self.skipTest('C compiler not available')
  root=Path(__file__).resolve().parent
  with tempfile.TemporaryDirectory()as d:
   fp=Path(d)/'recent.so';subprocess.run([cc,'-std=c11','-O2','-shared','-fPIC','-Wall','-Wextra','-Werror',str(root/'ctc_recent_completion.c'),'-lm','-o',str(fp)],check=True)
   lib=ctypes.CDLL(str(fp));lib.kws_recent_scratch_bytes.restype=ctypes.c_size_t
   scratch=ctypes.create_string_buffer(lib.kws_recent_scratch_bytes());fn=lib.kws_recent_completion
   fn.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_double)]
   rng=np.random.default_rng(1206)
   for i in range(40):
    x=np.ascontiguousarray(rng.normal(size=(i+2,12)),np.float32);q=np.ascontiguousarray(rng.integers(1,12,size=1+i%6),np.uint16);n=1+i%15;m=ctypes.c_double()
    self.assertEqual(fn(x.ctypes.data,len(x),x.shape[1],q.ctypes.data,len(q),n,scratch,ctypes.byref(m)),0)
    self.assertAlmostEqual(m.value,recent_completion_batch([x],q.tolist(),n)[0],places=11)
if __name__=='__main__':unittest.main()
