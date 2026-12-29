import ctypes,unittest,subprocess,tempfile,shutil,random
from pathlib import Path
from cascade_budget import SampleBudget,RisingGate
class CascadeNativeTests(unittest.TestCase):
    def test_replay_and_overflow(self):
        cc=shutil.which('gcc')or shutil.which('clang')
        if not cc:self.skipTest('C compiler unavailable')
        p=Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory()as tmp:
            so=Path(tmp)/'gate.so';subprocess.run([cc,'-std=c11','-O2','-shared','-fPIC','-Wall','-Wextra','-Werror',str(p/'cascade_gate.c'),'-lm','-o',str(so)],check=True)
            l=ctypes.CDLL(str(so));l.kws_cascade_gate_bytes.restype=ctypes.c_size_t
            U=ctypes.c_uint64;D=ctypes.c_double;I=ctypes.c_int
            l.kws_cascade_init.argtypes=[ctypes.c_void_p,U,U,U,U,D,D,D];l.kws_cascade_step.argtypes=[ctypes.c_void_p,U,U,ctypes.POINTER(D),ctypes.c_size_t,ctypes.POINTER(U),ctypes.POINTER(I)]
            for num,den,burst in [(1,2,1),(2,1,1),(1,1,2)]:
                s=ctypes.create_string_buffer(l.kws_cascade_gate_bytes());self.assertEqual(l.kws_cascade_init(s,num,den,burst,16000,.03,4,1e-15),0)
                b=SampleBudget(num,den,burst);g=RisingGate(.03,4);rng=random.Random(1220)
                for i in range(128):
                    v=[rng.random()**5 for _ in range(24)];flow=i//11;t=(i+1)*7680;h=g.step(flow,v);want=b.tick(t,any(h));m=U();call=I()
                    self.assertEqual(l.kws_cascade_step(s,t,flow,(D*len(v))(*v),len(v),ctypes.byref(m),ctypes.byref(call)),0)
                    self.assertEqual(m.value,sum(int(a)<<q for q,a in enumerate(h)));self.assertEqual(bool(call.value),want)
                old=bytes(s);self.assertEqual(l.kws_cascade_step(s,t,flow,(D*len(v))(*v),len(v),ctypes.byref(m),ctypes.byref(call)),-1);self.assertEqual(bytes(s),old)
            self.assertEqual(l.kws_cascade_init(s,1,2**64-1,1,16000,.03,4,1e-15),-1)
if __name__=='__main__':unittest.main()
