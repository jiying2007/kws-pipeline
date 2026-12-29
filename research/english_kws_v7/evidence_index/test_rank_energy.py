import ctypes as C,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from rank_proposal import candidate_features
class State(C.Structure):_fields_=[('prefix',C.c_uint64*320),('total',C.c_uint64),('samples',C.c_uint64)]
class TestRankEnergyC11(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(__file__).resolve().parent;f=Path(tmp.name)/'rank.so'
        subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p/'rank_energy.c'),'-lm','-o',str(f)],check=True);self.lib=C.CDLL(str(f));self.lib.kws_rank_energy_init.argtypes=[C.POINTER(State)];self.lib.kws_rank_energy_feed.argtypes=[C.POINTER(State),C.POINTER(C.c_int16),C.c_size_t];D=C.POINTER(C.c_double);self.lib.kws_rank_energy_scores.argtypes=[C.POINTER(State),D,C.c_size_t,D,D,D,D,D]
    @staticmethod
    def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_double))
    def test_wrap_and_chunk_invariance(self):
        rng=np.random.default_rng(12);tm=np.arange(80)*640+880;x=rng.integers(-20000,20001,tm[-1],dtype=np.int16);d=rng.uniform(size=(80,35,2));d[np.arange(35)[None,:]>np.arange(80)[:,None]]=np.inf;d[:,:4]=np.inf
        dur=np.array([9600.,11000.]);w=rng.normal(size=9);mu=rng.normal(size=9);sd=rng.uniform(.1,2,9);F,C0=candidate_features(d,tm,x,dur);expect=((F-mu)/sd)@w;z=np.empty_like(d);s=State();self.lib.kws_rank_energy_init(C.byref(s))
        # Offset cumulative sum near overflow, subtraction must be modulo-safe.
        s.total=2**64-1000;s.prefix[0]=s.total
        last=0
        for k,end in enumerate(tm):
            for a in range(last,end,97):
                b=x[a:min(a+97,end)];self.assertEqual(self.lib.kws_rank_energy_feed(C.byref(s),b.ctypes.data_as(C.POINTER(C.c_int16)),len(b)),0)
            self.assertEqual(self.lib.kws_rank_energy_scores(C.byref(s),self.ptr(d[k]),35,self.ptr(dur),self.ptr(w),self.ptr(mu),self.ptr(sd),self.ptr(z[k])),0);last=end
        np.testing.assert_allclose(-z[tuple(C0.T)],expect,atol=1e-10,rtol=0)
    def test_unavailable_and_invalid(self):
        s=State();self.lib.kws_rank_energy_init(C.byref(s));d=np.ones((5,2));out=np.zeros_like(d);dur=np.ones(2);p=np.ones(9)
        self.assertEqual(self.lib.kws_rank_energy_scores(C.byref(s),self.ptr(d),5,self.ptr(dur),self.ptr(p),self.ptr(p),self.ptr(p),self.ptr(out)),-1)
        x=np.zeros(880,np.int16);self.assertEqual(self.lib.kws_rank_energy_feed(C.byref(s),x.ctypes.data_as(C.POINTER(C.c_int16)),len(x)),0)
        self.assertEqual(self.lib.kws_rank_energy_scores(C.byref(s),self.ptr(d),5,self.ptr(dur),self.ptr(p),self.ptr(p),self.ptr(p),self.ptr(out)),-1)
if __name__=='__main__':unittest.main()
