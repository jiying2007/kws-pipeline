import ctypes as C,subprocess,tempfile,shutil,unittest
from pathlib import Path
from causal_peak_scheduler import PeakScheduler
class Query(C.Structure):
    _fields_=[('previous',C.c_double),('peak',C.c_double),('start',C.c_uint64),('pending',C.c_int)]
class State(C.Structure):
    _fields_=[('q',C.POINTER(Query)),('n',C.c_size_t),('floor',C.c_double),('drop',C.c_double),('tick',C.c_uint64),('wait',C.c_uint64),('mode',C.c_int)]
class Budget(C.Structure):
    _fields_=[(k,C.c_uint64) for k in ("rate","unit","capacity","credit","clock","calls")]
def build(path):
    p=Path(__file__).resolve().parent
    subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-shared','-fPIC',str(p/'causal_peak_scheduler.c'),'-lm','-o',str(path)],check=True)
    lib=C.CDLL(str(path));lib.kws_peak_init.argtypes=[C.POINTER(State),C.POINTER(Query),C.c_size_t,C.c_double,C.c_double,C.c_uint64,C.c_int];lib.kws_peak_reset.argtypes=[C.POINTER(State)];lib.kws_peak_step.argtypes=[C.POINTER(State),C.c_double,C.POINTER(C.c_double),C.POINTER(C.c_uint8)];lib.kws_peak_commit.argtypes=[C.POINTER(State),C.c_int,C.POINTER(C.c_uint8)];lib.kws_peak_budget_init.argtypes=[C.POINTER(Budget)]+[C.c_uint64]*4;lib.kws_peak_budget_tick.argtypes=[C.POINTER(Budget),C.c_uint64,C.c_int,C.POINTER(C.c_int)];return lib
class PeakCTests(unittest.TestCase):
    def test_parity_random(self):
        if not shutil.which('cc'):self.skipTest('C compiler unavailable')
        import random
        rng=random.Random(1224)
        with tempfile.TemporaryDirectory()as tmp:
            lib=build(Path(tmp)/'peak.so')
            for code,mode in enumerate(('rise','peak','retry')):
                g=PeakScheduler(.01,8,mode,2,.75);q=(Query*4)();s=State();self.assertEqual(lib.kws_peak_init(C.byref(s),q,4,.01,.75,2,code),0)
                for i in range(400):
                    flow=i//33
                    if i%33==0:lib.kws_peak_reset(C.byref(s))
                    r=2.0 if i%2 else 8.0;g.ratio=r;x=[10**rng.uniform(-5,0)for _ in range(4)];hit=g.step(flow,x);a=(C.c_double*4)(*x);b=(C.c_uint8*4)()
                    self.assertEqual(lib.kws_peak_step(C.byref(s),r,a,b),0);self.assertEqual(tuple(bool(x) for x in b),hit)
                    accepted=bool(any(hit)and rng.randrange(3)==0);g.commit(accepted,hit);self.assertEqual(lib.kws_peak_commit(C.byref(s),accepted,b),0)
    def test_invalid_no_mutation(self):
        if not shutil.which('cc'):self.skipTest('C compiler unavailable')
        with tempfile.TemporaryDirectory()as tmp:
            lib=build(Path(tmp)/'peak.so');q=(Query*2)();s=State();self.assertEqual(lib.kws_peak_init(C.byref(s),q,2,.01,.75,2,0),0);b=(C.c_uint8*2)()
            self.assertEqual(lib.kws_peak_step(C.byref(s),8,(C.c_double*2)(.1,float('nan')),b),-1);self.assertEqual(s.tick,0)

    def test_global_budget(self):
        if not shutil.which('cc'):self.skipTest('C compiler unavailable')
        with tempfile.TemporaryDirectory()as tmp:
            lib=build(Path(tmp)/'peak.so');b=Budget();self.assertEqual(lib.kws_peak_budget_init(C.byref(b),1,2,1,16000),0);c=C.c_int()
            for t,w,expect in ((5120,1,1),(7680,1,0),(37120,1,1),(40000,0,0),(2**64-1,1,1)):
                self.assertEqual(lib.kws_peak_budget_tick(C.byref(b),t,w,C.byref(c)),0);self.assertEqual(c.value,expect)
            self.assertEqual(lib.kws_peak_budget_tick(C.byref(b),2**64-1,1,C.byref(c)),-1)
