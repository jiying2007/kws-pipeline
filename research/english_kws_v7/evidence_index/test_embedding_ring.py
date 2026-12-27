import unittest,ctypes,subprocess,tempfile
from pathlib import Path
import numpy as np
from embedding_scan import interval_cosine_distance
class Ring(ctypes.Structure):
    _fields_=[('x',(ctypes.c_float*32)*35),('q',(ctypes.c_double*32)*2),('bias',ctypes.c_float*32),('head',ctypes.c_uint),('count',ctypes.c_uint)]
def load(path):
    lib=ctypes.CDLL(str(path));f=ctypes.POINTER(ctypes.c_float);lib.kws_embedding_init.argtypes=[ctypes.POINTER(Ring),f,f];lib.kws_embedding_tick.argtypes=[ctypes.POINTER(Ring),f,f];return lib
def ptr(a):return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
class EmbeddingRingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);p=Path(__file__).resolve().parent;f=Path(self.temp.name)/'ring.so'
        subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'embedding_ring.c'),'-lm','-o',str(f)],check=True);self.lib=load(f)
    def test_wrap_and_reset(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(80,32)).astype('float32');b=rng.normal(size=32).astype('float32');q=rng.normal(size=(2,32)).astype('float32');r=Ring()
        y=np.empty((len(x),35,2),np.float32)
        self.assertEqual(self.lib.kws_embedding_init(ctypes.byref(r),ptr(b),ptr(q)),0)
        for i,row in enumerate(x):self.assertEqual(self.lib.kws_embedding_tick(ctypes.byref(r),ptr(row),ptr(y[i])),0)
        z=interval_cosine_distance(x,np.eye(32),b,q);np.testing.assert_allclose(y,z,atol=2e-7)
        self.assertEqual(self.lib.kws_embedding_init(ctypes.byref(r),ptr(b),ptr(q)),0);self.assertEqual(r.count,0)
        self.assertEqual(self.lib.kws_embedding_tick(ctypes.byref(r),ptr(x[0]),ptr(y[0])),0);self.assertTrue(np.isinf(y[0]).all())
    def test_bad_input(self):
        r=Ring();x=np.full(32,np.nan,dtype='float32');q=np.ones((2,32),dtype='float32');self.assertNotEqual(self.lib.kws_embedding_init(ctypes.byref(r),ptr(x),ptr(q)),0)
    def test_prefix_invariance(self):
        a=np.random.default_rng(1).normal(size=(50,3));W=np.ones((3,4));b=np.zeros(4);q=np.ones((2,4))
        np.testing.assert_allclose(interval_cosine_distance(a,W,b,q)[:40],interval_cosine_distance(a[:40],W,b,q))
if __name__=='__main__':unittest.main()
