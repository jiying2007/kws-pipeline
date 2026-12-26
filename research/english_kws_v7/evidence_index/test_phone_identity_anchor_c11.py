import unittest,tempfile,subprocess,ctypes as C
from pathlib import Path
import numpy as np
from phone_identity_anchor import anchored_phone_scores
class TestPhoneIdentityAnchorC11(unittest.TestCase):
    def test_anchor_float(self):
        src=Path(__file__).resolve().parent;fp=C.POINTER(C.c_float);ip=C.POINTER(C.c_uint)
        with tempfile.TemporaryDirectory()as d:
            f=Path(d)/'a.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src/'phone_identity_anchor_c11.c'),'-lm','-o',str(f)],check=True)
            lib=C.CDLL(str(f));lib.kws_phone_anchor_tick.argtypes=[fp,C.c_size_t,ip,C.c_size_t,C.c_float,fp]
            rng=np.random.default_rng(910);p=rng.normal(size=(10,43)).astype(np.float32);ids=np.array([0,1,40,0],np.uint32);ref=anchored_phone_scores(p,ids)[0]
            a=np.empty(4,np.float32)
            for x,y in zip(p,ref):
                self.assertEqual(lib.kws_phone_anchor_tick(x.ctypes.data_as(fp),43,ids.ctypes.data_as(ip),4,3,a.ctypes.data_as(fp)),0);np.testing.assert_allclose(a,y,atol=1e-6)
