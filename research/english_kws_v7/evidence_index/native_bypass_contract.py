"""Validate a visible-window multirate encoder's learned bypass output."""
import numpy as np

def repeat_to_grid(native, factor, length):
    a=np.asarray(native)
    if a.ndim!=3 or type(factor) is not int or factor<1 or type(length) is not int or length<1:
        raise ValueError("invalid native grid contract")
    if not np.isfinite(a).all() or len(a)!=(length+factor-1)//factor:
        raise ValueError("invalid length or nonfinite native frames")
    return np.repeat(a,factor,axis=0)[:length]

def combine_visible(residual, upsample, scale):
    a,b,w=map(np.asarray,(residual,upsample,scale))
    if a.ndim!=3 or a.shape!=b.shape or w.shape!=(a.shape[-1],):
        raise ValueError("invalid bypass dimensions")
    if not all(np.isfinite(x).all() for x in (a,b,w)) or np.any(w<0) or np.any(w>1):
        raise ValueError("invalid bypass values")
    return a+(b-a)*w
