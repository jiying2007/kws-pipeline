import unittest,subprocess,tempfile,ctypes as C
from pathlib import Path
import numpy as np
from ordered_segment_graph import causal_emit
class TestOrderedSegmentEmitC11(unittest.TestCase):
    def test_no_reused_prefix(self):
        src=Path(__file__).resolve().parent;fp=C.POINTER(C.c_float);sp=C.POINTER(C.c_size_t)
        class S(C.Structure):_fields_=[('tick',C.c_size_t),('start',C.c_size_t)]
        with tempfile.TemporaryDirectory()as d:
            f=Path(d)/'a.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src/'ordered_segment_emit_c11.c'),'-lm','-o',str(f)],check=True);l=C.CDLL(str(f));l.kws_ordered_emit_tick.argtypes=[C.POINTER(S),fp,fp,C.c_size_t,C.c_float,sp,sp,sp,fp]
            q=np.full((4,4,2),-np.inf,np.float32);q[1,1,0]=1;q[3,3,0]=2;q[3,1,1]=.8
            valid=np.isfinite(q);v=np.where(valid,4*q-np.log(np.maximum(valid.sum((1,2)),1))[:,None,None],-np.inf);expected=[z[:3]for z in causal_emit(v)]
            s=S();out=[]
            for x in q:
                a,b=[np.ascontiguousarray(x[:,r])for r in (0,1)];st,en,r=C.c_size_t(),C.c_size_t(),C.c_size_t();v=C.c_float()
                ret=l.kws_ordered_emit_tick(C.byref(s),a.ctypes.data_as(fp),b.ctypes.data_as(fp),4,0,C.byref(st),C.byref(en),C.byref(r),C.byref(v));self.assertIn(ret,(0,1))
                if ret:out.append((st.value,en.value,r.value))
            self.assertEqual(out,expected)
