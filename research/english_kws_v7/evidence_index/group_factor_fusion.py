"""Reweight phones within already-fused coarse classes, preserving every class mass."""
from __future__ import annotations
import numpy as np
def fuse_group_factors(log_probs, factors, mapping, weight=.5):
    x=np.asarray(log_probs,dtype=np.float64);a=np.asarray(factors,dtype=np.float64)
    if x.ndim!=2 or a.shape!=x.shape or x.shape[1]!=len(mapping) or mapping[0]!=0 or any(type(k)is not int or k<=0 for k in mapping[1:]) or not np.isfinite(x).all() or not np.isfinite(a).all() or not 0<=weight<=1:raise ValueError("invalid factor input")
    out=x.copy()
    if weight==0:return out
    for k in sorted(set(mapping[1:])):
        inds=[i for i,j in enumerate(mapping) if j==k]
        if len(inds)==1:continue
        y=x[:,inds]+weight*a[:,inds]
        out[:,inds]=y+np.logaddexp.reduce(x[:,inds],axis=1,keepdims=True)-np.logaddexp.reduce(y,axis=1,keepdims=True)
    return out
