import ctypes as C,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from proposal import block_proposals
class Event(C.Structure):_fields_=[('start',C.c_int32),('end',C.c_int32),('role',C.c_int32),('confirm',C.c_int32),('distance',C.c_double)]
class State(C.Structure):_fields_=[('tick',C.c_int32),('best_start',C.c_int32),('best_end',C.c_int32),('best_role',C.c_int32),('block',C.c_uint),('used',C.c_uint),('best',C.c_double),('active',C.c_int),('finished',C.c_int)]
class TestProposalBlockC11(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(__file__).resolve().parent;f=Path(tmp.name)/'block.so'
        subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'proposal_block.c'),'-o',str(f)],check=True);self.lib=C.CDLL(str(f));self.lib.kws_block_init.argtypes=[C.POINTER(State),C.c_uint];self.lib.kws_block_push.argtypes=[C.POINTER(State),C.POINTER(C.c_double),C.c_size_t,C.POINTER(Event)];self.lib.kws_block_finish.argtypes=[C.POINTER(State),C.POINTER(Event)]
    def test_random_ties_partial_and_no_lookahead(self):
        rng=np.random.default_rng(8);x=rng.integers(0,6,(43,8,2)).astype(float);x[np.arange(8)[None,:]>np.arange(43)[:,None]]=np.inf
        for block in (1,4,7):
            st=State();e=Event();self.assertEqual(self.lib.kws_block_init(C.byref(st),block),0);out=[]
            def add(n):
                self.assertGreaterEqual(n,0)
                if n:out.append((e.start,e.end,e.role,e.confirm,e.distance))
            for row in x:add(self.lib.kws_block_push(C.byref(st),row.ctypes.data_as(C.POINTER(C.c_double)),len(row),C.byref(e)))
            add(self.lib.kws_block_finish(C.byref(st),C.byref(e)));self.assertEqual(out,block_proposals(x,block))
    def test_fail_closed_without_state_advance(self):
        st=State();e=Event();self.assertEqual(self.lib.kws_block_init(C.byref(st),4),0);x=np.array([[0.,0.],[np.inf,-np.inf]])
        self.assertEqual(self.lib.kws_block_push(C.byref(st),x.ctypes.data_as(C.POINTER(C.c_double)),2,C.byref(e)),-1);self.assertEqual(st.tick,0);self.assertEqual(st.used,0)
if __name__=='__main__':unittest.main()
