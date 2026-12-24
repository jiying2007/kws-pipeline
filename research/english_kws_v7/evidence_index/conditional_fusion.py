"""Offline coarse-manner acoustic fusion preserving CTC blank probability."""
from __future__ import annotations
import numpy as np
def fuse_nonblank(fine, coarse, mapping, aligned, weight=.5):
    """Log probability inputs. Aligned -1 leaves a fine frame unchanged.

    Normalize only the conditional nonblank distribution; exactly preserve
    blank and total nonblank mass. No coarse-silence-as-CTC-blank assumption.
    """
    f=np.asarray(fine,dtype=np.float64);c=np.asarray(coarse,dtype=np.float64);a=np.asarray(aligned)
    if f.ndim!=2 or c.ndim!=2 or min(f.shape+c.shape)<1 or len(mapping)!=f.shape[1] or len(a)!=len(f) or a.ndim!=1 or a.dtype.kind not in 'iu' or not np.isfinite(f).all() or not np.isfinite(c).all() or not 0<=weight<=1 or any(type(x)is not int or not 0<x<c.shape[1] for x in mapping[1:]) or mapping[0]!=0 or not ((a>=-1)&(a<len(c))).all():raise ValueError("invalid fusion inputs")
    out=f.copy()
    if weight==0:return out
    valid=a>=0
    x=f[valid,1:];y=x+weight*c[a[valid]][:,list(mapping[1:])]
    out[valid,1:]=y+np.logaddexp.reduce(x,axis=1,keepdims=True)-np.logaddexp.reduce(y,axis=1,keepdims=True)
    return out
