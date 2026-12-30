"""Full visible raw-Mel context control with relative frame offset and identical release grid."""
import numpy as np
from causal_blocks import RF,STRIDE,BLOCK
def raw16(w):
    x=np.lib.stride_tricks.sliding_window_view(w,RF,axis=-1)[:,::STRIDE]
    win=np.hanning(RF).astype(np.float32);p=abs(np.fft.rfft(x*win,n=512,axis=-1))**2
    f=1127*np.log1p((np.arange(257)*16000/512)/700);c=np.linspace(1127*np.log1p(20/700),1127*np.log1p(7600/700),82);weights=np.maximum(0,np.minimum((f[None,:]-c[:-2,None])/(c[1:-1,None]-c[:-2,None]),(c[2:,None]-f[None,:])/(c[2:,None]-c[1:-1,None])))
    m=np.log(np.maximum(p@weights.T,1e-10)).astype(np.float32);i=np.arange(m.shape[1]-BLOCK,m.shape[1]);ix=np.clip(i[:,None]+np.arange(-12,4),0,m.shape[1]-1)
    return m[:,ix].reshape(len(w),BLOCK,-1)
