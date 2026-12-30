"""Fixed visible-context Wav2Vec2 block geometry: no future beyond block availability."""
import numpy as np
STRIDE=320;RF=400;BLOCK=4;CONTEXT=16
def windows(pcm,block=BLOCK,context=CONTEXT):
    """Return windows, per-visible-output center/clock, no padded future.
    Left zero padding is declared; right partial blocks are not emitted.
    Each 4-output block shares the final physically available sample time.
    """
    x=np.asarray(pcm)
    if x.ndim!=1 or block<1 or context<block or not np.isfinite(x).all():raise ValueError('bad input')
    n=max(0,1+(len(x)-RF)//STRIDE);n=(n//block)*block
    if not n:return np.empty((0,RF+(context-1)*STRIDE),x.dtype),np.empty(0,np.int64),np.empty(0,np.int64)
    width=RF+(context-1)*STRIDE
    a=np.pad(x,((context-block)*STRIDE,0))
    frames=np.lib.stride_tricks.sliding_window_view(a,width)[::block*STRIDE][:n//block].copy()
    center=np.arange(n)*STRIDE+RF//2
    clock=np.repeat((np.arange(n//block)*block+block-1)*STRIDE+RF,block)
    assert len(frames)==n//block and clock[-1]<=len(x)
    return frames,center,clock
def normalize(w):
    x=np.asarray(w,dtype=np.float32)/32768
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-7)
def mel(w):
    """Raw same-context control: 5 x 80 mel windows, last 4 outputs, clipped to visible context."""
    x=np.lib.stride_tricks.sliding_window_view(w,RF,axis=-1)[:,::STRIDE]
    win=np.hanning(RF).astype(np.float32);p=abs(np.fft.rfft(x*win,n=512,axis=-1))**2
    f=1127*np.log1p((np.arange(257)*16000/512)/700);c=np.linspace(1127*np.log1p(20/700),1127*np.log1p(7600/700),82)
    weights=np.maximum(0,np.minimum((f[None,:]-c[:-2,None])/(c[1:-1,None]-c[:-2,None]),(c[2:,None]-f[None,:])/(c[2:,None]-c[1:-1,None])))
    m=np.log(np.maximum(p@weights.T,1e-10)).astype(np.float32);i=np.arange(m.shape[1]-BLOCK,m.shape[1]);ix=np.clip(i[:,None]+np.arange(-2,3),0,m.shape[1]-1)
    return m[:,ix].reshape(len(w),BLOCK,-1)
