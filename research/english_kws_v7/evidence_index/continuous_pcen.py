"""PCEN-lite recurrence from pinned main, applied to common English Mel energies.
The physical frame grid is independent of endpoint; complete rows only.
"""
import numpy as np
def mel_energy(pcm):
    x=np.asarray(pcm)
    if x.ndim!=1 or not np.issubdtype(x.dtype,np.signedinteger) or len(x)<400 or np.any(x<-32768) or np.any(x>32767):
        raise ValueError('expected mono PCM16, >=400 samples')
    # Same geometry as existing English log-Mel frontend, not 32-channel main geometry.
    a=np.lib.stride_tricks.sliding_window_view(x,400)[::160].astype(np.float64)
    a-=a.mean(1,keepdims=True)
    a=a-.97*np.concatenate([a[:,:1],a[:,:-1]],1)
    window=(.5-.5*np.cos(2*np.pi*np.arange(400)/399))**.85
    power=np.abs(np.fft.rfft(a*window,n=512,axis=1))**2
    mel=lambda f:1127*np.log1p(f/700)
    c=np.linspace(mel(20),mel(8000),82);f=mel(np.arange(257)*16000/512)
    w=np.maximum(0,np.minimum((f-c[:-2,None])/(c[1:-1,None]-c[:-2,None]),(c[2:,None]-f)/(c[2:,None]-c[1:-1,None])))
    return power@w.T
def logmel(e):
    return np.log(np.maximum(e,np.finfo(np.float32).eps)).astype(np.float32)
class PCEN:
    """80-band state initialized once, not per emitted segment."""
    def __init__(self):self.smooth=None
    def push(self,e):
        a=np.asarray(e,dtype=np.float64)
        if a.ndim!=2 or a.shape[1]!=80 or not np.isfinite(a).all() or np.any(a<0):
            raise ValueError('invalid energies')
        a=a/(32768.**2);out=np.empty_like(a)
        for i,row in enumerate(a):
            self.smooth=row.copy() if self.smooth is None else .975*self.smooth+.025*row
            out[i]=np.sqrt(row/(1e-6+self.smooth)**.98+2)-np.sqrt(2.)
        return out.astype(np.float32)
def complete_rows(start,cut):
    """Only grid rows fully within requested segment. PCEN state may precede start."""
    if start<0 or cut<start:raise ValueError('invalid boundaries')
    i=(start+159)//160;j=max(i,(cut-400)//160+1)
    return slice(i,j)
