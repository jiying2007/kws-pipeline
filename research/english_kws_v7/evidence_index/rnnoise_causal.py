"""Official RNNoise 0.2, causal 16/48 kHz FIR conversion and completed-frame availability."""
from pathlib import Path
import ctypes as C, numpy as np
from scipy.signal import firwin,upfirdn
FIR=firwin(61,1/3,window=('kaiser',5)).astype(np.float64)
HOP=160;FRAME=480;FIR_DELAY=20;RN_DELAY=320;TOTAL_DELAY=340
DEFAULT=Path('/tmp/v1267_neural/rnnoise-0.2/.libs/librnnoise.so.0.4.1')
def availability(stop):
    if type(stop) is not int or stop<1:raise ValueError('stop')
    return ((stop+TOTAL_DELAY+HOP-1)//HOP)*HOP
class RNNoise:
    def __init__(self,path=DEFAULT):
        self.lib=C.CDLL(str(path));lib=self.lib
        lib.rnnoise_get_size.restype=C.c_int;lib.rnnoise_get_frame_size.restype=C.c_int
        self.state_bytes=lib.rnnoise_get_size()
        if lib.rnnoise_get_frame_size()!=FRAME or self.state_bytes<=0:raise ValueError('ABI')
        lib.rnnoise_create.argtypes=[C.c_void_p];lib.rnnoise_create.restype=C.c_void_p
        lib.rnnoise_destroy.argtypes=[C.c_void_p];lib.rnnoise_destroy.restype=None
        lib.rnnoise_process_frame.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p];lib.rnnoise_process_frame.restype=C.c_float
    def process(self,pcm,neural=True):
        x=np.asarray(pcm,dtype=np.float64)
        if x.ndim!=1 or len(x)<640 or not np.isfinite(x).all():raise ValueError('visible PCM')
        n=(len(x)//HOP)*HOP
        u=np.ascontiguousarray(upfirdn(FIR*3,x[:n],up=3)[:3*n],dtype=np.float32)
        if neural:
            st=self.lib.rnnoise_create(None)
            if not st:raise RuntimeError('allocation')
            y=np.empty_like(u)
            try:
                for j in range(0,len(u),FRAME):
                    v=self.lib.rnnoise_process_frame(st,y[j:j+FRAME].ctypes.data,u[j:j+FRAME].ctypes.data)
                    if not np.isfinite(v):raise RuntimeError('VAD nonfinite')
            finally:self.lib.rnnoise_destroy(st)
        else:y=u
        d=upfirdn(FIR,y.astype(np.float64),down=3)[:n]
        lag=TOTAL_DELAY if neural else FIR_DELAY
        if not np.isfinite(d).all():raise RuntimeError('nonfinite')
        return d[lag:]
