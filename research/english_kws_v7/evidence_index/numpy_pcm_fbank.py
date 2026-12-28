"""Independent NumPy Kaldi-style 80-bin log-mel frontend for PCM16 at 16 kHz.
Fixed 25ms window/10ms shift, snip edges, zero dither, DC removal, 0.97
preemphasis, Povey window, 512 FFT, natural-log power mel (20 Hz–Nyquist).
No audio generation; only feature extraction from authorized PCM.
"""
import numpy as np
def mel80(pcm):
    x=np.asarray(pcm)
    if x.ndim!=1 or not np.issubdtype(x.dtype,np.signedinteger) or len(x)<400 or np.any(x<-32768) or np.any(x>32767):
        raise ValueError('expected mono 16 kHz PCM16 values, at least 400 samples')
    a=np.lib.stride_tricks.sliding_window_view(x,400)[::160].astype(np.float64)
    a-=a.mean(1,keepdims=True)
    a=a-.97*np.concatenate([a[:,:1],a[:,:-1]],1)
    window=(.5-.5*np.cos(2*np.pi*np.arange(400)/399))**.85
    power=np.abs(np.fft.rfft(a*window,n=512,axis=1))**2
    mel=lambda f:1127*np.log1p(f/700)
    centres=np.linspace(mel(20),mel(8000),82)
    f=mel(np.arange(257)*16000/512)
    left=centres[:-2,None];mid=centres[1:-1,None];right=centres[2:,None]
    weights=np.maximum(0,np.minimum((f-left)/(mid-left),(right-f)/(right-mid)))
    return np.log(np.maximum(power@weights.T,np.finfo(np.float32).eps)).astype(np.float32)
def stack_frames(x,hop=4,full=False):
    """Nonoverlapping fixed tick. Full 2x80 @20ms or mean-pair 4x40 @40ms.
    Pad only at known end of utterance; no inferred padding.
    """
    a=np.asarray(x)
    if a.ndim!=2 or a.shape[1]!=80 or not len(a) or not np.isfinite(a).all() or (hop,full) not in [(4,False),(2,True)]:
        raise ValueError('invalid features or clock')
    if not full:a=a.reshape(-1,40,2).mean(2)
    a=np.pad(a,((0,(-len(a))%hop),(0,0)))
    return a.reshape(-1,160)

def duplicate_pair_means(x):
    """Remove within-neighbor-bin information without changing dimensionality."""
    a=np.asarray(x)
    if a.ndim!=2 or a.shape[1]!=80 or not len(a) or not np.isfinite(a).all():
        raise ValueError('invalid 80-bin input')
    return np.repeat(a.reshape(-1,40,2).mean(2),2,axis=1)

def causal_residual(x,rate=.03,strength=.5):
    """Past-only exponential feature mean removal, reset state per utterance.
    Not Kaldi CMVN equivalence; no future frames, no learned parameters.
    """
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not 0<rate<=1 or not 0<=strength<=1:
        raise ValueError('bad adaptation')
    v=np.zeros(a.shape[1]);out=np.empty_like(a)
    for t,row in enumerate(a):
        out[t]=row-strength*v
        v=(1-rate)*v+rate*row
    return out
