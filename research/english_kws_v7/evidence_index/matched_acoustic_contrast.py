"""Fixed-grid matched acoustic contrast diagnostics, not a phoneme classifier.

Each pair has identical sample count, sample rate and nominal token schedule;
two independent latent draws per hypothesis. The signed cross-seed product
measures reproducible spectral differences rather than random seed variation.
No alignment optimisation or classifier score enters the feature extraction.
"""
import numpy as np

def spectral_grid(pcm, sr=24000):
    a=np.asarray(pcm,dtype=float)
    if a.ndim!=1 or not np.isfinite(a).all() or sr<16000 or sr>48000 or len(a)<int(.020*sr):
        raise ValueError("invalid waveform")
    n=int(round(.020*sr)); hop=int(round(.005*sr))
    starts=np.arange(0,len(a)-n+1,hop)
    frames=np.stack([a[j:j+n]for j in starts])
    win=np.hanning(n)
    power=abs(np.fft.rfft(frames*win,axis=1))**2/(np.sum(win**2)*n)
    freq=np.fft.rfftfreq(n,1/sr)
    edges=np.geomspace(150,8000,17)
    bands=np.stack([power[:,(freq>=l)&(freq<r)].sum(axis=1)for l,r in zip(edges[:-1],edges[1:])],axis=1)
    return starts+n//2,10*np.log10(np.maximum(bands,1e-10)),np.mean(frames*frames,axis=1)

def contrast(a0,b0,a1,b1):
    z=[np.asarray(x,float)for x in (a0,b0,a1,b1)]
    if any(x.ndim!=2 or x.shape!=z[0].shape or not np.isfinite(x).all() for x in z):
        raise ValueError("invalid matched features")
    a0,b0,a1,b1=z
    d0=a0-b0;d1=a1-b1
    return np.mean(d0*d1,axis=1),.5*np.mean((a0-a1)**2+(b0-b1)**2,axis=1)

def region_score(centers,effect,noise,active,left,right):
    c=np.asarray(centers);e=np.asarray(effect,float);n=np.asarray(noise,float);a=np.asarray(active,bool)
    if c.ndim!=1 or any(x.shape!=c.shape for x in (e,n,a)) or not np.isfinite(e).all() or not np.isfinite(n).all() or np.any(n<0) or left>=right:
        raise ValueError("invalid region features")
    use=(c>=left)&(c<right)&a
    if not np.any(use):return None
    return dict(frames=int(use.sum()),effect=float(e[use].mean()),noise=float(n[use].mean()))
