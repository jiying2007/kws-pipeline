"""Finite fixed-token TDT path mass. No greedy parity or calibrated posterior claim."""
import math
import numpy as np

def logsum(x, axis=-1):
    return np.logaddexp.reduce(x,axis=axis)

def exact_mass(token_logp, duration_logp, labels, blank, durations, terminal_label=False):
    """Exact-fill arcs, sigma=0. Input [T,U+1,V] and [T,U+1,D].
    Blank/zero forbidden. Standard final positive-duration blank; optional
    final positive-duration label policy is a diagnostic, not greedy decoding.
    """
    tmax,nu,nv=token_logp.shape
    if not (tmax>0 and nu==len(labels)+1 and duration_logp.shape==(tmax,nu,len(durations)) and len(set(durations))==len(durations) and min(durations)>=0 and all(0<=j<nv and j!=blank for j in labels) and 0<=blank<nv):
        raise ValueError("invalid lattice")
    if np.any(np.isnan(token_logp)) or np.any(np.isnan(duration_logp)):raise ValueError("NaN")
    a=np.full((tmax+1,nu),-np.inf,np.float64);a[0,0]=0.
    for t in range(tmax):
        for u in range(nu):
            z=a[t,u]
            for k,d in enumerate(durations):
                end=t+d
                if end>tmax:continue
                if d>0 and (end<tmax or u==nu-1):
                    x=z+token_logp[t,u,blank]+duration_logp[t,u,k]
                    a[end,u]=np.logaddexp(a[end,u],x)
                if u<nu-1 and (end<tmax or terminal_label and u==nu-2):
                    x=z+token_logp[t,u,labels[u]]+duration_logp[t,u,k]
                    a[end,u+1]=np.logaddexp(a[end,u+1],x)
    return float(a[tmax,-1])

def logsoftmax(x):
    x=np.asarray(x,dtype=np.float64);return x-logsum(x,axis=-1)[...,None]

def token_path(text,tokens,blank):
    """Deterministic minimum-piece lossless segmentation, not native SentencePiece encode."""
    s='▁'+'▁'.join(text.lower().split())
    by={v:k for k,v in tokens.items() if k!=blank and v and not v.startswith('<')}
    b={len(s):()}
    for i in reversed(range(len(s))):
        can=[(k,)+b[i+len(v)] for v,k in by.items() if s.startswith(v,i) and i+len(v) in b]
        if can:b[i]=min(can,key=lambda p:(len(p),p))
    if 0 not in b:raise ValueError("unsegmentable")
    assert ''.join(tokens[k] for k in b[0])==s
    return b[0]
