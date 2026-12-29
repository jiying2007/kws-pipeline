"""Exact known-region waveform insertion, matched shams, no phone truth claim."""
import numpy as np

def _pcm(x):
    a=np.asarray(x)
    if a.ndim!=1 or a.dtype!=np.int16 or len(a)<1:raise ValueError('mono int16 required')
    return a

def insert_segment(base,segment,pos,fade):
    a=_pcm(base);b=_pcm(segment)
    if type(pos)is not int or type(fade)is not int or not 0<pos<len(a) or fade<0 or 2*fade>len(b):raise ValueError('invalid insertion')
    q=b.astype(float)
    if fade:
        w=np.linspace(0.,1.,fade,endpoint=True)
        q[:fade]=q[:fade]*w+float(a[pos-1])*(1-w);q[-fade:]=q[-fade:]*w[::-1]+float(a[pos])*(1-w[::-1])
    return np.concatenate((a[:pos],np.rint(q).astype(np.int16),a[pos:]))

def matched_shams(donor,adjacent,seed,hop=240):
    """Equal duration and donor global RMS, limited by int16 clipping.
    Noise sham preserves slow amplitude; adjacent sham uses actual background.
    """
    d=_pcm(donor).astype(float);a=_pcm(adjacent).astype(float)
    if type(hop)is not int or hop<1:raise ValueError('bad hop')
    n=len(d);r=float(np.sqrt(np.mean(d*d)))
    if r<1:raise ValueError('silent donor')
    idx=list(range(0,n,hop));env=np.array([np.sqrt(np.mean(d[i:min(i+hop,n)]**2))for i in idx]);e=np.interp(np.arange(n),np.array(idx)+hop/2,env)
    rng=np.random.default_rng(seed);noise=rng.standard_normal(n)*e
    sample=np.interp(np.linspace(0,len(a)-1,n),np.arange(len(a)),a)
    def match(x):
        s=float(np.sqrt(np.mean(x*x)))
        if s<1:raise ValueError('silent sham')
        return np.rint(np.clip(x*r/s,-32768,32767)).astype(np.int16)
    return match(noise),match(sample)
