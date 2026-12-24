"""Monotonic complete-feature sequence alignment, not CTC or phone truth."""
from __future__ import annotations
import math
import numpy as np

def monotonic_mass(emissions, optional):
    """Sum scores over ordered stay/advance paths visiting every mandatory state.

    emissions[T,S] are log scores. Optional states may be skipped; each
    occupied state takes at least one frame. Adjacent equal labels remain
    distinct sequence states, so mass is path score, not a normalized word
    probability. No state may be revisited after advancing.
    """
    x=np.asarray(emissions,dtype=np.float64);opt=tuple(optional)
    if x.ndim!=2 or min(x.shape)<1 or len(opt)!=x.shape[1] or any(type(z) is not bool for z in opt) or all(opt) or np.isnan(x).any() or np.isposinf(x).any():raise ValueError("invalid sequence")
    T,S=x.shape
    pred=[]
    for s in range(S):
        a=[s]
        j=s-1
        while j>=0:
            a.append(j)
            if not opt[j]:break
            j-=1
        pred.append(a)
    pos=np.full(S,-np.inf)
    for s in range(S):
        pos[s]=x[0,s]
        if not opt[s]:break
    for t in range(1,T):
        pos=np.array([np.logaddexp.reduce(pos[pred[s]])+x[t,s] for s in range(S)])
    end=[]
    for s in range(S-1,-1,-1):
        end.append(s)
        if not opt[s]:break
    return float(np.logaddexp.reduce(pos[end]))
