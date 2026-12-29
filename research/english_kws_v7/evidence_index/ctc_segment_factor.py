"""Exact zero/one-token CTC segment mass and factorized identity fusion.

A segment may emit no token (all blank), or exactly one token (one
contiguous nonblank run). Multiple-token paths are outside this segment
contract. Normalization conditions on the segment emitting at most one.
This is not the original full CTC path model.
"""
import numpy as np

def zero_one_scores(log_probs,max_duration):
    x=np.asarray(log_probs,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or type(max_duration)!=int or max_duration<1 or not np.isfinite(x).all() or not np.allclose(np.logaddexp.reduce(x,axis=1),0,atol=1e-5,rtol=0):
        raise ValueError("invalid segment log-probabilities")
    T,C=x.shape;D=max_duration;out=np.zeros((T,D,C),dtype=float)
    for s in range(T):
        before=0.;during=np.full(C-1,-np.inf);after=during.copy()
        for d in range(1,min(D,T-s)+1):
            a=x[s+d-1];after=np.logaddexp(after,during)+a[0];during=np.logaddexp(during,before)+a[1:];before+=a[0]
            y=np.r_[before,np.logaddexp(during,after)];out[s+d-1,d-1]=y
    return out

def log_normalize(x):
    x=np.asarray(x,dtype=float)
    if x.ndim<1 or x.shape[-1]<1 or not np.isfinite(x).all():raise ValueError("invalid logits")
    return x-np.logaddexp.reduce(x,axis=-1,keepdims=True)

def factorized_fusion(timing,identity,identity_mix=1.):
    """Keep timing blank/phone mass exactly; mix conditional label scores."""
    a=log_normalize(timing);b=log_normalize(identity)
    if a.shape!=b.shape or a.shape[-1]<2 or not np.isfinite(identity_mix) or not 0<=identity_mix<=1:raise ValueError("invalid fusion inputs")
    mass=np.logaddexp.reduce(a[...,1:],axis=-1,keepdims=True)
    cond_a=a[...,1:]-mass
    cond_b=b[...,1:]-np.logaddexp.reduce(b[...,1:],axis=-1,keepdims=True)
    c=log_normalize((1-identity_mix)*cond_a+identity_mix*cond_b)
    return np.concatenate([a[...,:1],mass+c],axis=-1)
