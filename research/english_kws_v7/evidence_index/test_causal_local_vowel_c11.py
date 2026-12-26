import ctypes as C,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from causal_local_vowel import frame_features,causal_windows,ridge_scores,decisions,decode_events
F=C.c_float;D=C.c_double;I=C.c_int;U=C.c_uint64;S=C.c_size_t;H=C.c_int16
class Tables(C.Structure):_fields_=[('win',D*400),('re',D*256),('im',D*256),('weight',(D*2)*257),('index',(H*2)*257)]
class Model(C.Structure):_fields_=[('w',(F*3)*101),('mean',F*100),('scale',F*100),('dim',S),('adapt',I)]
class State(C.Structure):_fields_=[('pcm',H*400),('frames',(F*20)*5),('mean',F*20),('used',S),('frames_seen',S),('slot',S),('samples',U),('valid',I),('quiet',I),('gate',I*5),('run',I*2),('off',I*2),('armed',I*2),('failed',I)]
Emit=C.CFUNCTYPE(I,C.c_void_p,U,C.POINTER(F),I,I,I)
class TestCausalLocalVowelC11(unittest.TestCase):
 def test_full_pcm_stream(self):
  src=Path(__file__).resolve().parent;rng=np.random.default_rng(18);x=np.r_[np.zeros(1230),10000*np.sin(np.arange(4200)*2*np.pi*160/16000),rng.normal(0,1500,1600),np.zeros(9600)].astype(np.int16)
  with tempfile.TemporaryDirectory()as d:
   f=Path(d)/'x.so';subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src/'causal_local_vowel_c11.c'),str(src/'pcm40_c11.c'),'-lm','-o',str(f)],check=True);lib=C.CDLL(str(f));lib.kws_pcm40_init_tables.argtypes=[C.POINTER(Tables)];lib.kws_local_vowel_reset.argtypes=[C.POINTER(State)];lib.kws_local_vowel_push.argtypes=[C.POINTER(State),C.POINTER(Tables),C.POINTER(Model),C.POINTER(H),S,Emit,C.c_void_p];lib.kws_local_vowel_push.restype=I;t=Tables();lib.kws_pcm40_init_tables(C.byref(t))
   for dim,adapt in ((20,0),(100,0),(100,1)):
    m=Model();m.dim=dim;m.adapt=adapt;w=rng.normal(0,.01,(dim+1,3)).astype(np.float32);w[-1,0]=.8;w[-1,2]=.1;mu=np.zeros(dim,np.float32);sd=np.ones(dim,np.float32);np.ctypeslib.as_array(m.w)[:len(w)]=w;np.ctypeslib.as_array(m.mean)[:dim]=mu;np.ctypeslib.as_array(m.scale)[:dim]=sd;s=State();lib.kws_local_vowel_reset(C.byref(s));a,b,g,ts=causal_windows(*frame_features(x),adapt=bool(adapt));sc=ridge_scores(b if dim==20 else a,(w,mu,sd));roles=decisions(sc,g);ev=decode_events(roles,ts);rows=[];events=[]
    @Emit
    def emit(_,t,p,gate,role,event):
     rows.append((int(t),int(gate),int(role),[p[i]for i in range(3)]))
     if event>=0:events.append((int(t),int(event)))
     return 0
    for k in range(0,len(x),173):
     z=x[k:k+173];self.assertEqual(lib.kws_local_vowel_push(C.byref(s),C.byref(t),C.byref(m),z.ctypes.data_as(C.POINTER(H)),len(z),emit,None),0)
    self.assertEqual([q[:3]for q in rows],[(int(t),int(gate),int(r))for t,gate,r in zip(ts,g,roles)]);np.testing.assert_allclose([q[3]for q in rows],sc,atol=2e-6);self.assertEqual(events,ev)
    m.scale[0]=0.;self.assertEqual(lib.kws_local_vowel_push(C.byref(s),C.byref(t),C.byref(m),x.ctypes.data_as(C.POINTER(H)),0,emit,None),-1)

 def test_callback_failure_terminal(self):
  src=Path(__file__).resolve().parent
  with tempfile.TemporaryDirectory()as d:
   f=Path(d)/'x.so';subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(src/'causal_local_vowel_c11.c'),str(src/'pcm40_c11.c'),'-lm','-o',str(f)],check=True);lib=C.CDLL(str(f));lib.kws_pcm40_init_tables.argtypes=[C.POINTER(Tables)];lib.kws_local_vowel_reset.argtypes=[C.POINTER(State)];lib.kws_local_vowel_push.argtypes=[C.POINTER(State),C.POINTER(Tables),C.POINTER(Model),C.POINTER(H),S,Emit,C.c_void_p];lib.kws_local_vowel_push.restype=I
   t=Tables();lib.kws_pcm40_init_tables(C.byref(t));s=State();lib.kws_local_vowel_reset(C.byref(s));m=Model();m.dim=20
   for i in range(20):m.scale[i]=1
   x=np.zeros(1600,dtype=np.int16);ptr=x.ctypes.data_as(C.POINTER(H));seen=[]
   @Emit
   def fail(_,ts,p,g,r,e):seen.append(int(ts));return 1
   self.assertEqual(lib.kws_local_vowel_push(C.byref(s),C.byref(t),C.byref(m),ptr,len(x),fail,None),-1);self.assertEqual(seen,[1040]);self.assertEqual(s.samples,1040);self.assertEqual(s.failed,1)
   self.assertEqual(lib.kws_local_vowel_push(C.byref(s),C.byref(t),C.byref(m),ptr,560,fail,None),-1);self.assertEqual(s.samples,1040)
   lib.kws_local_vowel_reset(C.byref(s));self.assertEqual(s.samples,0);self.assertEqual(s.failed,0)
